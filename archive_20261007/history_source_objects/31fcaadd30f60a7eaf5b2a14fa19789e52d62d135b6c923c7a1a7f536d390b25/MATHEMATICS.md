This adaptation freezes two current convex heads during each feature-space step.
It does not compute the total derivative through their re-estimation.

Let h_i be the shared representation and D_i=[1,h_i]. The real FIT IDs define
complementary, label-blind roles A and B. For S in {A,B}, u_S is the mean target
vector calculated only from S. W_S minimizes the smooth-absolute risk on S,
using y_i/u_S and ridge 0.0001 on the non-intercept coefficients. Thus perturbing
B labels leaves the current W_A and u_A exactly unchanged for a fixed h.

For i in B, c_i=D_i W_A diag(u_A/u_FIT), with the analogous opposite-head
prediction on A. The declared risk units u_FIT are calculated on FIT, not query.
They are shared risk weighting; no claim is made that every upstream target
operation is role-independent. Define H_i as the non-intercept rows of the
corresponding scaled head. With both heads fixed, the derivative of

    R(h)=1/n sum_i sum_t [sqrt((c_it-y_it/u_FIT,t)^2+0.01^2)-0.01]

is G_i=loss_derivative(c_i-y_i/u_FIT) H_i^T / n. The implementation stores the
unaveraged G and fits the same normalized negative-gradient direction as the
actual legacy control. The layer's random tanh features and Gaussian draws use
the exact same allocation, sequence, seed and initialization as that control.

Given the fitted direction d_i, v_i=d_i H_i, the line objective R(alpha) uses
c_i+alpha v_i. Its second derivative is the mean sum of positive smooth-loss
curvatures times v_it^2, so it is convex. The derivative is bracketed and solved
for nonnegative alpha; a half step cannot increase this fixed-head risk. This
is verified numerically against finite differences, actual role-head predictions
and objective decrease. All heads are then re-estimated, which can increase
the re-estimated cross-head risk. That risk is separately recorded; overall
monotonicity or generalization improvement is not claimed.

The final deployment head uses all FIT rows. The shared representation itself
has seen both roles' labels through earlier functional steps. Reusing A/B for
64 layers is not fresh per-layer sample splitting, end-to-end honesty or an
application of a sample-splitting generalization theorem.

Primary foundations are [RFRBoost](https://proceedings.mlr.press/v267/zozoulenko25a.html)
and the sample-splitting motivation in
[ResFGB](https://proceedings.mlr.press/v80/nitanda18a.html). This is a local
adaptation, not the complete algorithm or guarantee from either paper.

The earlier V36 uses two separate A-only-trained neural representations and
freezes them before self/opposite-role head estimation; it does not feed the
opposite-head held-row loss back as a shared representation functional gradient.
V19 generates a rule dictionary on A and estimates global absolute-loss rule
coefficients on E. Label-role separation is therefore not new in this project;
the new object is the current complementary-head feature-space gradient and
convex directional risk during recursive representation construction.
