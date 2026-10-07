from pathlib import Path
import ast
O=Path(__file__).resolve().parent;H=O/'adapter'
p=H/'main.py';s=p.read_text()
s=s.replace("if not 0<=int(v['epoch'])<=180:raise ValueError('Cold epoch cap')","if isinstance(v['epoch'],bool) or int(v['epoch'])!=v['epoch'] or not 0<=int(v['epoch'])<=180:raise ValueError('Cold epoch cap')")
s=s.replace("if not 0<=int(selected_settings['epochs'])<=180:raise ValueError('Refit cap')","if isinstance(selected_settings['epochs'],bool) or int(selected_settings['epochs'])!=selected_settings['epochs'] or not 0<=int(selected_settings['epochs'])<=180:raise ValueError('Refit cap')")
s=s.replace(";branch_gradient_max={k:0.",";cross_gate_max_abs_gradient=0.;branch_gradient_max={k:0.")
s=s.replace("            grad=torch.nn.utils.clip_grad_norm_", "            cross_gate_max_abs_gradient=max(cross_gate_max_abs_gradient,float(net.cross_gate.grad.detach().abs().max()) if net.cross_gate.grad is not None else 0.)\n            grad=torch.nn.utils.clip_grad_norm_")
s=s.replace("selected_terminal_parameter_distance=nonzero,gate_tanh_selected", "selected_terminal_parameter_distance=nonzero,cross_gate_max_abs_gradient=cross_gate_max_abs_gradient,cross_gate_terminal_max_abs_motion=float((terminal.net.cross_gate.detach()-initial_state['cross_gate']).abs().max()),cross_gate_selected_max_abs_motion=float((model.net.cross_gate.detach()-initial_state['cross_gate']).abs().max()),gate_tanh_selected")
ast.parse(s);p.write_text(s,encoding='utf-8')
p=H/'run.py';s=p.read_text()
s=s.replace("original_order=net.cross_moment_active;original_transfer=net.transfer.forward;original_label=net.label.forward", "original_order=net.cross_moment_active;original_transfer=net.transfer.forward;original_label=net.label.forward;original_gate=net.cross_gate.detach().clone()")
s=s.replace("            permuted=net(q,memory,labels.flip(0),mask)","            net.cross_gate.zero_();zero_gate=net(q,memory,labels,mask);net.cross_gate.copy_(original_gate)\n            permuted=net(q,memory,labels.flip(0),mask)")
s=s.replace("net.cross_moment_active=original_order;net.transfer.forward=original_transfer;net.label.forward=original_label", "net.cross_moment_active=original_order;net.transfer.forward=original_transfer;net.label.forward=original_label\n        with torch.no_grad():net.cross_gate.copy_(original_gate)")
s=s.replace("cross_moment_toggle=gap(baseline,swapped),legal_fit_label_reverse_permutation=gap(baseline,permuted)","cross_moment_toggle=gap(baseline,swapped),fixed_zero_gate=gap(baseline,zero_gate),fixed_pair_label_association_reverse_permutation=gap(baseline,permuted),association_permutation_scope='Reverses label-feature pairing at fixed parameters/fit normalizer; does not preserve every query weighted marginal and is not an accuracy certificate'")
ast.parse(s);p.write_text(s,encoding='utf-8')
# Replace duplicate attempt narratives while retaining old report/snapshot as immutable evidence.
p=O/'MODEL_DECISION.md';s=p.read_text();a=s.index('## Executed generated tensor contracts');s=s[:a]+'''## Executed generated tensor contracts, explicit attempts

Attempt1 ran21 tensor checks with7.160102844238281GiB preimport RAM; its same-run source hash84408... is recorded in the engineering history. Attempt2 added the two explicit Tensor/trace-tuple API contracts and ran23 checks with7.270610809326172GiB preimport RAM; the current engineering/TENSOR_CONTRACT_REPORT.json is the exact evidence. Both are generated fixtures, native1, measured totalCPUcap20/reserve2, zero actual fits or official data/checkpoint access. No claim that these RAM observations describe a later adapter run.

Same-seed shared initialization matches original pooled graph; zero gate latent/output matches. Initial gate gradient is zero; manually activated generated head gives nonzero gate gradient. Masked gate gradient is zero. Fixed-parameter excluded support label output and gradient dependency is zero; gate/key/label/transfer FD pass with unchanged neighborhoods. Equal-marginal association discrimination was tested in the centered tensor kernel. This is not a whole-pipeline LOO test. A newly instantiated masked zero gate participates in optimizer/gradient clipping; initialization/function equivalence does not promise historical whole-training bitwise equivalence. A bounded generated training replay will directly report comparison, not assume it.

Independent v3 adapter source is being prepared under adapter; no gate, freeze or actual launch exists. Any real run requires root full source/helper review and separate authorization. All selected/terminal/own-refit states must persist before cold checks; own probes use fit-X and support labels only, with no probe-query target metrics. Coefficients, labels, weights, per-row predictions and actual private diagnostics remain private.
''';p.write_text(s,encoding='utf-8')
print('Added private gate metrics, mechanism probes, and exact attempt narrative.')
