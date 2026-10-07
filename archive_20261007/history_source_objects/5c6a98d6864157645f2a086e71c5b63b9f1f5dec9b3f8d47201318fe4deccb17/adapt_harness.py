"""One-time copy into a new, then frozen, experiment source directory."""
from pathlib import Path
here=Path(__file__).resolve().parent
target=here.parent/'structural_dream_20260927_r17_roots/research.py'
if target.exists():raise FileExistsError(target)
text=(here.parent/'structural_dream_20260927_r16_conditional/research.py').read_text(encoding='utf-8')
text=text.replace("    if scope == 'time':", "    if scope == 'both':\n        pred = raw.copy()\n    elif scope == 'time':")
text=text.replace("This screen freezes either Iron or Time; declare a separate dual deployment experiment", "Unknown predeclared target deployment")
text=text.replace("not in ('iron','time')", "not in ('iron','time','both')")
text=text.replace("Declare one deployment target", "Declare a deployment target")
anchor="        verify_hashes(protocol['inputs'])\n        verify_hashes(job['source_hashes'])\n    except Exception:"
extra="""        if scope == 'both':
            result['active_target_diagnostics']=dict(target='both',
                evaluation_wmape=(result['raw_metrics']['wmape_iron']+result['raw_metrics']['wmape_time'])/2,
                training_wmape=(result['fitted_training_metrics']['wmape_iron']+result['fitted_training_metrics']['wmape_time'])/2,
                inactive_columns='None; both outputs independently evaluated')
"""
assert anchor in text
text=text.replace(anchor,extra+anchor)
target.write_text(text,encoding='utf-8')
print(target)
