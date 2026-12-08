"""Release guards for the official model and legacy evaluation isolation."""
import hashlib,json,os,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import part3.run as entry

ROOT=Path(__file__).resolve().parents[1]

class Part3ReleaseTests(unittest.TestCase):
    def test_official_registry_matches_published_weights_and_selection(self):
        model=json.loads((ROOT/'part3/assets/main_model.json').read_text())
        selection=json.loads((ROOT/'part3/assets/efficient/selection_frozen.json').read_text())['methods']['four_13']
        self.assertEqual(model['model_id'],'four_13_gpu')
        self.assertEqual((model['base_steps'],model['FM_NFE'],model['geometry']),(4,1,'gpu'))
        self.assertFalse(model['online_SAM'])
        self.assertEqual(model['alpha'],selection['alpha'])
        self.assertEqual(model['head_checkpoint_step'],selection['checkpoint_step'])
        for key in ['student','head','base']:
            p=ROOT/'part3/weights'/model[key]
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),model[key+'_sha256'])

    def test_default_and_legacy_dispatch_are_different_model_families(self):
        for command,folder,name in [('infer','efficient_refinement','infer_efficient.py'),('evaluate','efficient_refinement','evaluate_efficient_public.py'),('legacy-evaluate','boundary_transport','evaluate_public.py')]:
            with patch.object(entry,'initialize',return_value=ROOT/'outputs/unused'),patch.object(entry.runpy,'run_path')as run,patch.object(sys,'argv',['part3/run.py',command]):
                entry.main()
                self.assertEqual(Path(run.call_args.args[0]),ROOT/'part3'/folder/name)

    def test_initialization_keeps_legacy_and_official_selection_separate(self):
        with TemporaryDirectory()as directory:
            legacy=Path(directory)/'legacy';official=Path(directory)/'official'
            with patch.object(entry,'WORK',legacy),patch.dict(os.environ,{'PART3_EFFICIENT_WORK_DIR':str(official)}):
                self.assertEqual(entry.initialize(),official)
                a=json.loads((legacy/'evaluation/selection_frozen.json').read_text())['methods']
                b=json.loads((official/'evaluation/selection_frozen.json').read_text())['methods']
                self.assertEqual(a['fm_13']['alpha'],1.)
                self.assertEqual(b['four_13']['alpha'],.5)
                self.assertNotIn('four_13',a)
                self.assertNotIn('fm_13',b)
                before=(legacy/'evaluation/selection_frozen.json').read_bytes()
                entry.initialize()
                self.assertEqual((legacy/'evaluation/selection_frozen.json').read_bytes(),before)

if __name__=='__main__':unittest.main()
