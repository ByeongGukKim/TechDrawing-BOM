"""Exact v3 detection for the exact original PDF, portable output only."""
import argparse,os,sys,subprocess,hashlib,datetime,uuid
from pathlib import Path
from portable_export import export
BASE=Path(__file__).resolve().parent
ORIGINAL_HASH='61d15691a808837fb6692b4d11e22e33e08b4845ad3f2f38a5fabe45520f5b81'
def choose_pdf(arg):
 if arg:return Path(arg).resolve(strict=True)
 files=sorted((BASE/'input').glob('*.pdf'))
 if len(files)!=1:raise SystemExit('input 폴더에 PDF 1개를 넣거나 명령에 PDF 경로를 지정하세요.')
 return files[0].resolve()
def find_font(arg=None):
 paths=[arg,Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/'arialbd.ttf',Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),Path('/System/Library/Fonts/Supplemental/Arial Bold.ttf')]
 for p in paths:
  if p and Path(p).is_file():return str(Path(p).resolve())
 raise SystemExit('폰트 경로를 --font 로 지정하세요.')
def new_root(base=BASE/'output'):
 root=Path(base)/('BOM_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);root=root.resolve();root.mkdir(parents=True,exist_ok=False);return root
def main():
 p=argparse.ArgumentParser();p.add_argument('pdf',nargs='?');p.add_argument('--output-dir',type=Path,default=BASE/'output');p.add_argument('--font');p.add_argument('--detect-only',action='store_true');a=p.parse_args();pdf=choose_pdf(a.pdf)
 if hashlib.sha256(pdf.read_bytes()).hexdigest()!=ORIGINAL_HASH:raise SystemExit('원본 PDF 전용입니다. 신규 PDF는 test_new_pdf.py 를 사용하세요.')
 root=new_root(a.output_dir);env=os.environ.copy();env.update(BOM_PDF=str(pdf),BOM_OUTPUT=str(root),BOM_FONT=find_font(a.font))
 for k in ('BOM_PREVIEW_CODE','BOM_DETECT_ONLY','BOM_RESUME_RENDER'):env.pop(k,None)
 if a.detect_only:env['BOM_DETECT_ONLY']='1'
 subprocess.run([sys.executable,'-X','utf8',str(BASE/'original_v3'/'build_bom.py')],env=env,check=True)
 print('OUTPUT:',root if a.detect_only else export(root,pdf=pdf))
if __name__=='__main__':main()

