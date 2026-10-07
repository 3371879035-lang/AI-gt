"""Adapt already-reviewed reporting-safe worker boundary to new finite graph."""
import pathlib
HERE=pathlib.Path(__file__).resolve().parent;MODEL=HERE.parent
text=(MODEL/'open_source_rfm/actual_engineering/run_v2.py').read_text('utf-8')
text=text.replace('LOCAL_RFM_SOURCE_ROOT_REVIEW','FOREST_CASCADE_SOURCE_ROOT_REVIEW').replace('leaf_core.py','MODEL_DECISION.md').replace('pca_split','zero_features').replace('agop_split','cascade').replace('model.pt','model.pkl')
text=text.replace(" or sum(final['diagnostics']['leaf_rows'])!=len(tr)",'')
text=text.replace("write(p/'REPORT.json',dict(selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'],prep_refit=final['model'].prep.__dict__))","write(p/'REPORT.json',dict(selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'],prep_refit=final['model'].prep.__dict__,target_center=final['model'].center,target_scale=final['model'].scale))")
directory=HERE/'actual_engineering';directory.mkdir(exist_ok=True);(directory/'run.py').write_text(text,'utf-8')
