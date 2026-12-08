"""Part3 entry point; immutable published assets, isolated generated outputs."""
import argparse,hashlib,json,os,runpy,shutil,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'boundary_transport'))
from locations import WORK,ROOT

def initialize_legacy():
    for name in ['models','references','evaluation','cache','offset_cache','teachers','logs']:(WORK/name).mkdir(parents=True,exist_ok=True)
    for name in ['split.json','scale_fit.json']:
        target=WORK/name
        if not target.exists():shutil.copy2(HERE/'assets'/name,target)
    selection=WORK/'evaluation/selection_frozen.json'
    if not selection.exists():shutil.copy2(HERE/'assets/selection_frozen.json',selection)
    manifest=json.loads((HERE/'weights/manifest.json').read_text())
    for name,item in manifest.items():
        source=HERE/'weights'/name
        if hashlib.sha256(source.read_bytes()).hexdigest()!=item['sha256']:raise ValueError(f'Published checkpoint hash mismatch: {name}')
        target=WORK/('references' if name=='base_recurrent_13.pt' else 'models')/name
        if not target.exists():shutil.copy2(source,target)
    (WORK/'PUBLISHED_WEIGHTS.json').write_text(json.dumps({'source':'part3/weights','existing_runtime_files_preserved':True},indent=2)+'\n')
    for name in ['test_summary.json','analysis.json','test_base.csv','selected_fm_13.csv','selected_fm_37.csv','selected_fm_73.csv','selected_continued_13.csv']:
        target=WORK/'evaluation'/name
        if not target.exists():shutil.copy2(ROOT/'results/part3'/name,target)


def initialize():
    initialize_legacy()
    efficient=Path(os.environ.get('PART3_EFFICIENT_WORK_DIR',ROOT/'outputs/part3_efficient')).expanduser().resolve()
    for folder in ['models','references','evaluation','base_four','base_single','single_teachers','logs']:
        (efficient/folder).mkdir(parents=True,exist_ok=True)
    assets=HERE/'assets/efficient'
    for name in ['config.json','selection_frozen.json']:
        target=efficient/('evaluation/selection_frozen.json' if name=='selection_frozen.json' else name)
        if not target.exists():shutil.copy2(assets/name,target)
    weights=HERE/'weights/efficient';manifest=json.loads((weights/'manifest.json').read_text())
    for name,item in manifest.items():
        source=weights/name
        if hashlib.sha256(source.read_bytes()).hexdigest()!=item['sha256']:raise ValueError(f'Efficient checkpoint hash mismatch: {name}')
        target=efficient/('references' if name=='base_reg_13.pt' else 'models')/name
        if not target.exists():shutil.copy2(source,target)
    (efficient/'PUBLISHED_WEIGHTS.json').write_text(json.dumps({'source':'part3/weights/efficient','official_model':'four_13_gpu','existing_runtime_files_preserved':True},indent=2)+'\n')
    return efficient


def main():
    official={'infer':'infer_efficient.py','prepare':'prepare_efficient.py','train':'train_efficient.py','select':'select_efficient.py','evaluate':'evaluate_efficient_public.py','benchmark':'benchmark_efficient.py','check':'check_efficient.py'}
    legacy={'infer':'predict.py','prepare':'prepare.py','teacher':'teacher.py','train':'train.py','select':'dev_select.py','evaluate':'evaluate_public.py','check':'check_public.py'}
    commands=['init',*official,'teacher','base-train','dynamic-train','dynamic-select','dynamic-evaluate',*['legacy-'+n for n in legacy]]
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=commands)
    args=p.parse_args(sys.argv[1:2]);remaining=sys.argv[2:];efficient=initialize()
    if args.command=='init':print('Official Part3 workspace:',efficient,'; legacy workspace:',WORK);return
    if args.command in official:
        script=HERE/'efficient_refinement'/official[args.command];sys.path.insert(0,str(script.parent))
    elif args.command.startswith('legacy-') or args.command=='teacher':
        command=args.command.removeprefix('legacy-')
        script=HERE/'boundary_transport'/legacy[command]
    elif args.command.startswith('dynamic-'):
        target=Path(os.environ.get('PART3_DYNAMIC_WORK_DIR',ROOT/'outputs/part3_dynamic')).expanduser().resolve();target.mkdir(parents=True,exist_ok=True)
        filename={'dynamic-train':'train_dynamic.py','dynamic-select':'evaluate_dynamic.py','dynamic-evaluate':'evaluate_dynamic.py'}[args.command]
        script=HERE/'dynamic_feedback'/filename;sys.path.insert(0,str(script.parent))
        if args.command!='dynamic-train':remaining=['dev' if args.command=='dynamic-select' else 'test',*remaining]
    else:
        target=Path(os.environ.get('PART3_BASE_WORK_DIR',ROOT/'outputs/part3_base')).expanduser().resolve();target.mkdir(parents=True,exist_ok=True)
        for name in ['split.json','scale_fit.json']:
            if not (target/name).exists():shutil.copy2(HERE/'assets'/name,target/name)
        script=HERE/'base_training/train.py';sys.path.insert(0,str(script.parent))
    sys.argv=[str(script),*remaining];runpy.run_path(str(script),run_name='__main__')
if __name__=='__main__':main()
