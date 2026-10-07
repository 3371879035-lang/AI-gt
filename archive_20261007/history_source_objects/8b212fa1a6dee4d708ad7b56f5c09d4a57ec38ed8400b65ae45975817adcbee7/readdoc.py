import zipfile,re,sys
p=r"C:\Users\huani\.dsh\attachments\v1\files\09\097ca92282964cb6becff3af0071e4d2db9c5b6f117dc1b71bf8187b1e64349e\对.docx"
z=zipfile.ZipFile(p)
xml=z.read("word/document.xml").decode("utf-8","ignore")
xml=re.sub(r"</w:p>","\n",xml)
txt=re.sub(r"<[^>]+>","",xml)
txt=re.sub(r"\n{3,}","\n\n",txt)
print("chars:",len(txt))
print(txt[:4000])