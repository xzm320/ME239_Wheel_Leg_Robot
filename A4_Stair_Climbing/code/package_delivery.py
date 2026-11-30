"""Package only final implementation, dependencies, and measured deliverables."""
from pathlib import Path
import hashlib
import json
import zipfile
import shutil

ROOT=Path(__file__).resolve().parents[2]
A4=ROOT/'A4_Stair_Climbing'
OUT=A4/'results'
files=[ROOT/'README.md',ROOT/'LICENSE',A4/'README.md',A4/'requirements.txt',A4/'run_all.bat']
for name in ['planner.py','stair_sequence.py','contact_qp.py','validate_stairs.py','certify_contacts.py','render_recording.py','plot_validation.py','audit_recording.py','export_keyframes.py','check_k3_margin.py','compare_posture.py','tune_posture.py','test_contact_sequence.py','build_report.py','package_delivery.py']:
    files.append(A4/'code'/name)
for name in ['Robot_Parameters_V2.json','v2sim.py','geometry_check_v2.py']:
    files.append(ROOT/'00_Shared'/name)
files.extend((ROOT/'00_Shared/model').glob('*.xml'))
files.extend([ROOT/'00_Shared/model/build_mjcf.py',ROOT/'00_Shared/model/bumps.bin'])
for pattern in ['A4_validated_*.json','A4_validated_*.npz','A4_validated_*.mp4','A4_validated_*_final.png','A4_qp_*.json','A4_validation_*.png','A4_strategy_comparison.png','A4_explanation.md','A4_quick_guide.txt','A4_recording_audit.json','A4_keyframes.csv','A4_K3_geometry_bound.json','A4_posture_comparison.*','A4_posture_before_after.png','A4_posture_search.json','A4_support_settling_search.json','A4_posture_timestep_search.json','A4_contact_timing_search.json','A4_smooth_support_search.json','A4_forward_bias_search.json']:
    files.extend(OUT.glob(pattern))
files.extend((A4/'revision_before_posture').glob('*.npz'))
files.append(OUT/'A4_early_support_search.json')
files.extend([A4/'code/tune_roll.py',OUT/'A4_roll_search.json'])
files.append(OUT/'A4_data_schema.json')
files.extend((A4/'revision_before_posture').glob('*.json'))
files.extend((A4/'revision_before_posture').glob('*.py'))
files.extend((ROOT/'README/figures').glob('*.png'))
manifest={str(p.relative_to(ROOT)).replace('\\','/'):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
manifest_path=OUT/'A4_manifest.json'
manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
files.append(manifest_path)
destination=A4/'A4_delivery_posture_v2.zip'
with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for path in files:
        archive.write(path,path.relative_to(ROOT),compress_type=zipfile.ZIP_STORED if path.suffix=='.mp4' else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(destination) as archive:
    damaged=archive.testzip()
    if damaged:
        raise RuntimeError(f'Corrupt archive entry: {damaged}')
print(destination,len(files),destination.stat().st_size)
review=A4/'delivery_posture_v2'
review.mkdir(exist_ok=True)
for name in ['A4_validated_150_300.mp4','A4_validated_170_280.mp4','A4_posture_comparison.png','A4_posture_before_after.png','A4_quick_guide.txt','A4_explanation.md','A4_validation_150_300.png','A4_validation_170_280.png']:
    shutil.copy2(OUT/name,review/name)
print('Review files:',review)
