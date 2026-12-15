"""Launch an isolated run. Only the original drawing set is supported."""
import argparse, datetime, hashlib, os, pathlib, subprocess, sys, uuid
p=argparse.ArgumentParser();p.add_argument('pdf',type=pathlib.Path);p.add_argument('--output-dir',type=pathlib.Path,default=pathlib.Path('output'));p.add_argument('--font',type=pathlib.Path);p.add_argument('--detect-only',action='store_true');args=p.parse_args()
pdf=args.pdf.resolve(strict=True)
if hashlib.sha256(pdf.read_bytes()).hexdigest()!='61d15691a808837fb6692b4d11e22e33e08b4845ad3f2f38a5fabe45520f5b81':
    sys.exit('This version has page-specific ROI and manual coordinates. Only the exact original PDF is supported. Reconfigure for any other PDF.')
root=(args.output_dir/('BOM_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])).resolve();root.mkdir(parents=True,exist_ok=False)
env=os.environ.copy();env.update(BOM_PDF=str(pdf),BOM_OUTPUT=str(root));env.pop('BOM_PREVIEW_CODE',None);env.pop('BOM_DETECT_ONLY',None);env.pop('BOM_RESUME_RENDER',None)
if args.font:env['BOM_FONT']=str(args.font.resolve(strict=True))
if args.detect_only:env['BOM_DETECT_ONLY']='1'
folder=pathlib.Path(__file__).resolve().parent
subprocess.run([sys.executable,str(folder/'build_bom.py')],env=env,check=True)
if not args.detect_only:subprocess.run([sys.executable,str(folder/'workbook_bom.py')],env=env,check=True)
print('OUTPUT:',root if args.detect_only else root.with_suffix('.zip'))
