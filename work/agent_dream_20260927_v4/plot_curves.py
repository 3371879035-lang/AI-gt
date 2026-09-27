from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent
a=json.loads((H/'R17_RESULTS.json').read_text());b=json.loads((H/'R18_RESULTS.json').read_text())
fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
for r,fold in enumerate(('dev0','dev1')):
    for c,seed in enumerate((260927,260928)):
        ax=axes[r,c]
        for result,name,label,color in ((a,'tree_separate','Constant leaves','tab:blue'),(b,'local_slopes','Local slopes','tab:orange')):
            curve=result['details'][f'{fold}/{name}_{seed}']['learner']['inner']['curve']
            for key,style,role in (('training_normalized_mae','--','train'),('inner_stop_normalized_mae','-','inner stop')):
                ax.plot([p['epoch'] for p in curve],[100*p[key] for p in curve],style,color=color,label=f'{label}: {role}')
        ax.set(title=f'{fold}, seed {seed}',xlabel='Epoch',ylabel='Training-normalized MAE (%)',ylim=(2,9))
        ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8)
fig.suptitle('R17 -> R18: training gains exceed inner-stop gains')
fig.tight_layout();fig.savefig(H/'R17_R18_CURVES.png',dpi=150);plt.close(fig)
print(H/'R17_R18_CURVES.png')
