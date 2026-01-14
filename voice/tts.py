from gtts import gTTS

def text_speech(text,filename="answer.mp3"):
    gTTS(text).save(filename)
    return filename



