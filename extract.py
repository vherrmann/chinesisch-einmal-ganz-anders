import numpy as np
import sys
import fitz
import cv2
import pytesseract
import os
from PIL import Image
import re
from contextlib import contextmanager
import csv
from pinyin import to_pinyin_basic

global logpath
logpath = None


@contextmanager
def log_prefix(prefix):
    global logpath
    if logpath is None:
        logpath = []
    logpath += [prefix]
    try:
        yield
    finally:
        logpath.pop()


def get_logpath():
    global logpath
    return logpath


def log_img(img, name):
    if debugp:
        path = "debug/" + "/".join(get_logpath()) + "/" + name + ".png"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.fromarray(img).save(path)


def extract_sticky_notes(doc):
    sticky_notes = []

    for page_num, page in enumerate(doc):
        annot = page.first_annot
        while annot:
            if annot.type[1] == "Text":  # "Text" = sticky note
                info = annot.info

                sticky_notes.append(
                    {
                        "page": page_num,
                        "rect": annot.rect,  # location on page
                        "author": info.get("title", None),  # author name
                        "content": info.get("content", None),  # the note text
                        "creation_date": info.get("creationDate"),  # may not exist
                        "mod_date": info.get("modDate"),
                        "icon": info.get("icon", None),  # e.g., "Note", "Comment", ...
                    }
                )
            annot = annot.next
    return sticky_notes


def pdf_loc_to_image_loc(pt, dpi):
    return (pt[0] * dpi / 72, pt[1] * dpi / 72)


def pdf_page_to_np_array(page, dpi):
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )


def extract_vocab_groups(doc, target_color, dpi):
    "Returns all pages containing the target_color as a list of images represented by numpy arrays."

    vocab_groups = []

    notes = extract_sticky_notes(doc)

    for ni, note in enumerate(notes):
        with log_prefix(f"Group {ni:03d}"):
            next_note_page = (
                notes[ni + 1]["page"] if ni + 1 < len(notes) else doc.page_count + 1
            )
            next_note_loc = notes[ni + 1]["rect"] if ni + 1 < len(notes) else None
            page_array = []
            for i, page in enumerate(doc[note["page"] : next_note_page + 1]):
                img = pdf_page_to_np_array(page, dpi)

                # crop by sticky note location
                if i == 0:
                    loc = note["rect"]
                    x0, y0 = pdf_loc_to_image_loc((loc.x0, loc.y0), dpi)
                    img = img[int(y0) :, :, :]
                elif i == next_note_page - note["page"] and next_note_loc is not None:
                    x0, y0 = pdf_loc_to_image_loc(
                        (next_note_loc.x0, next_note_loc.y0), dpi
                    )
                    img = img[: int(y0), :, :]

                mask = np.all(img == target_color, axis=-1)
                if np.any(mask):
                    page_array.append(img)
                    print(f"Group {ni}; Page {i};{i+note["page"]}: shape={img.shape}")
                    log_img(img, f"page_{i:03d}")
                else:
                    print(
                        f"Group {ni}; Page {i};{i+note["page"]}: target color not found"
                    )
            [chapter, type, count] = note["content"].split(";")
            vocab_groups.append(
                {
                    "chapter": chapter,
                    "type": type,
                    "count": int(count),
                    "pages": page_array,
                }
            )
    return vocab_groups


def determine_components_of_img(img, target_color, tolerance, dilate_pixels):
    "Returns number of connected components and labels array."
    target_color = target_color[::]  # RGB to BGR
    lower = np.array([max(0, c - tolerance) for c in target_color], dtype=np.uint8)
    upper = np.array([min(255, c + tolerance) for c in target_color], dtype=np.uint8)
    mask = cv2.inRange(img, lower, upper)

    # enlarge mask (tubenumgebung)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * dilate_pixels + 1, 2 * dilate_pixels + 1)
    )
    mask_dilated = cv2.dilate(mask, kernel, iterations=1)

    mask_inv = cv2.bitwise_not(mask_dilated)
    num_labels, labels = cv2.connectedComponents(mask_inv)

    return num_labels, labels


def mean_threshold(img, ksize, thresh, flip=False):
    mean = cv2.blur(img, (ksize, ksize))

    if flip:
        out = np.where(thresh < mean, 0, 255).astype(np.uint8)
    else:
        out = np.where(mean < thresh, 0, 255).astype(np.uint8)
    return out


def clean_img(img):
    # blurred = cv2.medianBlur(img, 1)
    grayImage = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # (thresh, binaryImage) = cv2.threshold(grayImage, 150, 255, cv2.THRESH_BINARY)
    # binaryImage = cv2.adaptiveThreshold(
    #     grayImage, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    # )
    (thresh, binaryImage) = cv2.threshold(
        grayImage, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # # denoise
    kernel = np.ones((2, 2), np.uint8)
    denoisedImg = cv2.morphologyEx(binaryImage, cv2.MORPH_CLOSE, kernel)

    # remove all black pixels that are not part of larger black regions
    denoisedImg = cv2.bitwise_or(
        denoisedImg, mean_threshold(denoisedImg, ksize=10, thresh=200)
    )

    return denoisedImg


def clean_text_component(img, padding=10):
    # find bounding box around non-white pixels
    coords = cv2.findNonZero(255 - img)
    x, y, w, h = cv2.boundingRect(coords)

    cropped = img[y : y + h, x : x + w]

    new_width = w + 2 * padding
    new_height = h + 2 * padding

    padded_crop = np.full((new_height, new_width), 255, dtype=np.uint8)

    padded_crop[padding : padding + h, padding : padding + w] = cropped

    return padded_crop


def split_img_into_text_components(img, line_thickness):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (img.shape[1], line_thickness))
    horizontal_lines = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel, iterations=2)

    mask_inv = cv2.bitwise_not(horizontal_lines)
    num_labels, labels = cv2.connectedComponents(mask_inv)

    text_components = []
    for label in range(1, num_labels):  # skip background
        region_mask = (labels == label).astype(np.uint8) * 255
        x, y, w, h = cv2.boundingRect(region_mask)
        sub_img = img[y : y + h, x : x + w].copy()
        sub_mask = region_mask[y : y + h, x : x + w]
        sub_img[sub_mask == 0] = 255  # white background outside region

        sub_img = clean_text_component(sub_img)
        text_components.append(sub_img)

        log_img(sub_img, f"tc{label:03d}")
    return text_components


# restrict to numbers for numCpts
def img_to_string(img, lang, dpi, psm, numbersp=False):
    if lang == "chi_tra" or lang == "chi_sim":
        dataDir = "./tessdata_chi"
    else:
        dataDir = "./tessdata_best"
    custom_config = rf"--tessdata-dir {dataDir} -l {lang} --dpi {dpi} --psm {psm}"
    if numbersp:
        custom_config += " -c tessedit_char_whitelist=0123456789"
    text = pytesseract.image_to_string(img, config=custom_config)
    return text.strip()


def extract_vocab_from_img(img, target_color, tolerance, dilate_pixels):
    num_labels, labels = determine_components_of_img(
        img, target_color, tolerance, dilate_pixels
    )

    binaryImage = clean_img(img)
    subRegions = []
    for label in range(2, num_labels):  # skip background and surrounding region
        region_mask = (labels == label).astype(np.uint8) * 255
        x, y, w, h = cv2.boundingRect(region_mask)
        sub_img = binaryImage[y : y + h, x : x + w].copy()
        sub_mask = region_mask[y : y + h, x : x + w]
        sub_img[sub_mask == 0] = 255  # white background outside region
        subRegions.append({"rec": (x, y, w, h), "img": sub_img})
        log_img(sub_img, f"sub_img_{label:03d}")
    subImgs = list(
        map(lambda x: x["img"], sorted(subRegions, key=lambda x: x["rec"][0]))
    )

    assert len(subImgs) == 4, (
        get_logpath(),
        f"Expected 4 sub-images, found {len(subImgs)}",
    )

    [numSubImg, charSubImg, pinyinSubImg, gerSubImg] = subImgs

    with log_prefix("NumCpts"):
        numCptsTx = [
            img_to_string(numCpt, "deu", dpi=dpi, psm=7, numbersp=True)
            for numCpt in split_img_into_text_components(numSubImg, line_thickness=10)
        ]
    with log_prefix("CharCpts"):
        charCptsTx = [
            img_to_string(charCpt, "chi_tra", dpi=dpi, psm=7)
            for charCpt in split_img_into_text_components(charSubImg, line_thickness=15)
        ]
    # FIXME: far too unreliable
    # with log_prefix("PinyinCpts"):
    #     pinyinCptsTx = [
    #         img_to_string(pinyinCpt, "chi_sim", dpi=dpi, psm=7)
    #         for pinyinCpt in split_img_into_text_components(
    #             pinyinSubImg, line_thickness=15
    #         )
    #     ]
    pinyinCptsTx = list(map(to_pinyin_basic, charCptsTx))
    with log_prefix("GerCpts"):
        gerCptsTx = [
            img_to_string(gerCpt, "deu", dpi=dpi, psm=6)
            for gerCpt in split_img_into_text_components(gerSubImg, line_thickness=5)
        ]

    # gerCpts may have multiple lines
    newGerCptsTx = []
    for gerCptTx in gerCptsTx:
        if len(newGerCptsTx) == 0:
            newGerCptsTx.append(gerCptTx)
        elif (newGerCptsTx[-1] == "" or newGerCptsTx[-1][-1] != ";") and (
            gerCptTx == "" or re.fullmatch(r"\(.+\).+", gerCptTx, re.DOTALL)
        ):
            newGerCptsTx.append(gerCptTx)
        else:
            newGerCptsTx[-1] = newGerCptsTx[-1] + " " + gerCptTx
    gerCptsTx = newGerCptsTx

    assert len(numCptsTx) == len(charCptsTx) == len(pinyinCptsTx) == len(gerCptsTx), (
        get_logpath(),
        f"Mismatch in number of components: {len(numCptsTx)} numbers, "
        f"{len(charCptsTx)} characters, {len(pinyinCptsTx)} pinyin, {len(gerCptsTx)} german",
        numCptsTx,
        charCptsTx,
        pinyinCptsTx,
        gerCptsTx,
    )

    return (numCptsTx, charCptsTx, pinyinCptsTx, gerCptsTx)


if __name__ == "__main__":
    pdf_path = sys.argv[1]
    debugp = "--debug" in sys.argv
    dpi = 400
    target_color = np.array([255, 0, 0])
    tolerance = 1
    dilate_pixels = 2

    doc = fitz.open(pdf_path)

    try:
        pageI = int(sys.argv[int(sys.argv.index("--page")) + 1])
        img = pdf_page_to_np_array(doc[pageI], dpi)
        with log_prefix(f"Group Test"):
            (numCptsTx, charCptsTx, pinyinCptsTx, gerCptsTx) = extract_vocab_from_img(
                img, target_color, tolerance, dilate_pixels
            )
            for n, c, p, g in zip(numCptsTx, charCptsTx, pinyinCptsTx, gerCptsTx):
                print(f"{n}\t{c}\t{p}\t{g}")
        exit(0)
    except ValueError:
        None

    vocab_groups = extract_vocab_groups(doc, target_color, dpi)
    for i, group in enumerate(vocab_groups):
        with log_prefix(f"Group {i:03d}"):
            print(f"Group {i:03d}")
            (numTx, charTx, pinyinTx, gerTx) = ([], [], [], [])
            for pi, page in enumerate(group["pages"]):
                with log_prefix(f"Page {pi:03d}"):
                    print(f"Page {pi:03d}")
                    print(get_logpath())
                    (numCptsTx, charCptsTx, pinyinCptsTx, gerCptsTx) = (
                        extract_vocab_from_img(
                            page, target_color, tolerance, dilate_pixels
                        )
                    )
                    numTx += numCptsTx
                    charTx += charCptsTx
                    pinyinTx += pinyinCptsTx
                    gerTx += gerCptsTx
            for n, c, p, g in zip(numTx, charTx, pinyinTx, gerTx):
                print(f"{n}\t{c}\t{p}\t{g}")
            assert len(numTx) == group["count"], (
                get_logpath(),
                f"Expected {group['count']} entries, found {len(numTx)}",
            )
        group["vocab"] = list(zip(numTx, charTx, pinyinTx, gerTx))

    with open("vocab_extracted.csv", "w", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Chapter", "Type", "Number", "Character", "Pinyin", "German"])
        for group in vocab_groups:
            for n, c, p, g in group["vocab"]:
                writer.writerow([group["chapter"], group["type"], n, c, p, g])

# types: gr,wi,lek,üb,zu

# TODO: track source page
