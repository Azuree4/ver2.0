from pathlib import Path
import runpy,shutil
base=Path(__file__).resolve().parent
test=base/'Kiem_tra_Gemini'
test.mkdir(exist_ok=True)
for file in (base/'Tai_len_Gemini').iterdir():
    if file.name[:2] in ['02','03','05','08','10']:
        shutil.copyfile(file,test/file.name)
runpy.run_path(str(test/'03_H9_424.txt'),run_name='__main__')

