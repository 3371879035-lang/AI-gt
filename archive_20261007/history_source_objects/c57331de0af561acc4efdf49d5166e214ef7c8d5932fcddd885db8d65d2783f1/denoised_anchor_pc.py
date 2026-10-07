"""Train-only masked reconstruction before parent-centered PC adaptation.

This transfers feature structure rather than compressing the complete teacher
prediction into a small network. Masked views use only supplied official
training rows, introduce no additional labeled rows, and never fit query data.
"""
import copy
import numpy as np
import torch
from joint_pc import JointPredictiveCoding, JointEnergyNetwork, fit_predict as fit_joint


class DenoisedAnchorPC(JointPredictiveCoding):
    def __init__(self, config, names, seed):
        super().__init__(config, names, seed)
        if self.origin != 'parent' or self.use_parent_context:
            raise ValueError('This mechanism needs an explicit parent origin without parent context')
        self.pretrain_epochs = int(config.get('pretrain_epochs', 20))

    def freeze_representation(self):
        for name, parameter in self.network.named_parameters():
            parameter.requires_grad_(name.startswith(('initial_head.', 'group_target_heads.')))

    def initialize(self, x, y, parent=None):
        target = super().initialize(x, y, parent)
        observed = torch.from_numpy(self.transform(x, parent))
        generator = torch.Generator().manual_seed(self.seed + 419)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=.002, weight_decay=.01)
        batch = int(self.config.get('batch_size', 128))
        self.pretrain_curves = []
        for epoch in range(1, self.pretrain_epochs + 1):
            self.network.train(); total = 0.
            order = torch.randperm(len(observed), generator=generator)
            for start in range(0, len(order), batch):
                ix = order[start:start+batch]
                clean = observed[ix]
                mask = torch.rand(clean.shape, generator=generator) < .2
                masked = clean.masked_fill(mask, 0.)
                state = self.network.encode(masked)
                zeros = clean.new_zeros((len(ix), 2))
                losses = []
                for j, (decoder, group) in enumerate(zip(self.network.decoders, self.network.groups)):
                    decoded = decoder(torch.cat([state[:, j], zeros, zeros], 1))
                    # Predict all original observed fields, emphasizing missing ones.
                    losses.append(((decoded-clean[:, group]).square() * (1+mask[:, group].float())).mean())
                loss = torch.stack(losses).mean()
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 5.)
                optimizer.step(); total += float(loss.detach()) * len(ix) / len(observed)
            self.pretrain_curves.append({'epoch': epoch, 'phase': 'train_only_masked_reconstruction',
                                         'train_reconstruction_loss': total, 'query_inputs_used': False})
        self.freeze_representation()
        return target

    def predict_with_steps(self, x, parent=None, steps=None, diagnostics=False):
        prediction = super().predict_with_steps(x, parent, steps, diagnostics)
        # Float32 log/exp round-off must not fabricate a zero-epoch improvement.
        if getattr(self, 'physical_epochs', None) == 0:
            exact = np.asarray(parent, float).copy()
            return (exact, prediction[1]) if diagnostics else exact
        return prediction

    def transform_manifest(self):
        manifest = super().transform_manifest()
        manifest.update(model_class='DenoisedAnchorPC', pretrain_epochs=self.pretrain_epochs,
                        physical_epochs=getattr(self, 'physical_epochs', None),
                        representation_fit_scope='training inputs only; no validation rows',
                        physical_trainable_scope='initial_head and group_target_heads only',
                        extra_labeled_rows=False, external_pretrained_weights=False)
        return manifest

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        m = saved['manifest']
        if m.get('model_class') != 'DenoisedAnchorPC':
            raise ValueError('Incorrect reconstruction PC checkpoint')
        obj = cls(m['config'], m['names'], m['seed'])
        for key in ('feature_mean', 'feature_scale', 'target_location', 'target_scale', 'train_mean_y', 'log_lower', 'log_upper'):
            setattr(obj, key, np.asarray(m[key], float))
        obj.network = JointEnergyNetwork(copy.deepcopy(obj.config), len(obj.feature_mean))
        obj.network.load_state_dict(saved['network'])
        obj.physical_epochs = m['physical_epochs']
        obj.freeze_representation(); obj.network.eval()
        return obj


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None):
    if selected_settings is not None:
        if selection_y is not None:
            raise ValueError('Outer query labels are prohibited')
        if selected_settings.get('pretrain_epochs') != config.get('pretrain_epochs', 20):
            raise ValueError('Frozen reconstruction training length mismatch')
    result = fit_joint(config, x, y, parent, qx, qparent, names, seed,
                       selection_y=selection_y, selected_settings=selected_settings,
                       callback=callback, model_class=DenoisedAnchorPC)
    model = result['model']
    model.physical_epochs = result['selected_settings']['epochs']
    result['selected_settings']['pretrain_epochs'] = model.pretrain_epochs
    result['selected_iterations'] += model.pretrain_epochs
    result['curves'] = model.pretrain_curves + result['curves']
    result['prediction'] = model.predict(qx, qparent)
    result['train_prediction'] = model.predict(x, parent)
    return result
