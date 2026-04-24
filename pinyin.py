from pypinyin_dict.phrase_pinyin_data import cc_cedict
from pypinyin import pinyin, Style
from pypinyin.contrib.tone_convert import tone2_to_tone
import zhon
import subprocess
import tempfile
import re

### Copied from https://github.com/vherrmann/chinese-anki-decks


def opencc_convert(hanzi, config):
    with tempfile.NamedTemporaryFile(mode="r") as fpo:
        with tempfile.NamedTemporaryFile(mode="w") as fpi:
            fpi.write(hanzi)
            fpi.flush()

            subprocess.run(["opencc", "-i", fpi.name, "-o", fpo.name, "-c", config])

            fpo.seek(0)
            return fpo.read()


def to_simplified(hanzi):
    return opencc_convert(hanzi, "t2s.json")


# make pinyin results more accurate
cc_cedict.load()


# FIXME: This is not locale specific (does e.g. not respect taiwanes pronounciation of 星期)
# FIXME: does not work for e.g. 我星期一去打籃球, since the tone of 一 is changed
def to_pinyin_basic(txtTrad):
    # pypinyin does not work well with traditional characters
    txt = to_simplified(txtTrad)

    # This function does not work well if there are non-hanzi characters in the input
    def hanzi_to_pinyin(hanzi):
        # Generate pinyin with ü instead of v
        pin = pinyin(hanzi, style=Style.TONE2, neutral_tone_with_five=True, v_to_u=True)
        # Correct the pinyin for 不 and 一
        # We don't change the tones for multiple third tones, since
        # this this is quite hard (you need to chunk the words correctly)
        # and also people do in fact say the third tones when speaking slowly.

        pinList = [p[0] for p in pin]

        for i, h in reversed(list(enumerate(hanzi[:-1]))):
            next_tone = int(re.search(r"\d+", pinList[i + 1]).group(0))

            # if the next hanzi is 個, it is as if the next tone is 4
            if hanzi[i + 1] == "個":
                next_tone = 4

            new_tone = None
            if h == "不":
                if next_tone == 4:
                    new_tone = 2
                else:
                    new_tone = 4
            elif h == "一":
                if next_tone in [1, 2, 3]:
                    new_tone = 4
                elif next_tone == 4:
                    new_tone = 2
            if new_tone is not None:
                pinList[i] = re.sub(r"\d+", str(new_tone), pinList[i])

        return tone2_to_tone(" ".join(pinList))

    # This returns a list. For every non-hanzi characters there is an empty string
    # Blocks of hanzi characters are contained as a chunk
    regex = rf"[{zhon.hanzi.characters}]+"
    res = re.sub(regex, lambda m: hanzi_to_pinyin(m.group(0)), txt)
    return res
