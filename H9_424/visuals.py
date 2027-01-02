from pathlib import Path
import hashlib,io,json,re
from reportlab import rl_config
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from PIL import Image
base=Path(__file__).resolve().parent
v=next((base.parent/'khu_shade').glob('v4'))
d=v/'output_28/H9_anh_phoi_nguong_424'
dest=base/'Tai_len_Gemini'
files=sorted((base/'anh_phoi').glob('*.jpg'))
assert len(files)==45
rl_config.useA85=0
for original in [True,False]:
    name='10_Anh_goc_45.pdf' if original else '09_Anh_do_45_va_bang_H9.pdf'
    docs=files if original else [v/'charuco9x9_debug.png']+[d/(f.stem+'_ketqua.png') for f in files]
    doc=Canvas(str(dest/name),pagesize=(1000,610),pageCompression=1)
    doc.setTitle(name[:-4])
    for i,f in enumerate(docs,1):
        doc.setFont('Helvetica-Bold',14)
        doc.drawString(24,580,f.stem)
        doc.drawRightString(975,580,f'{i} / {len(docs)}')
        if original:
            data=str(f)
        else:
            with Image.open(f) as img:
                img=img.convert('RGB')
                img.thumbnail((1600,900))
                buf=io.BytesIO()
                img.save(buf,'JPEG',quality=89,subsampling=0)
                data=ImageReader(io.BytesIO(buf.getvalue()))
        doc.drawImage(data,20,14,width=960,height=554,preserveAspectRatio=True)
        doc.showPage()
    doc.save()
    block=(dest/name).read_bytes()
    assert len(re.findall(rb'/Type\s*/Page\b',block))==len(docs)
    if original:
        offsets={f.name:block.index(f.read_bytes()) for f in files}
        meta={f.name:[offsets[f.name],f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest()] for f in files}
        (base/'jpeg_meta.json').write_text(json.dumps(meta))
    print(name,len(block),flush=True)

