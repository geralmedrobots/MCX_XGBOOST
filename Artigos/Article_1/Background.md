# Title
Fast inverse estimation of skin physiological parameters from diffuse reflectance using Monte Carlo simulated data combined with an extreme gradient boosting algorithm

# Novelty claim
A simple and fast machine learning algorithm for estimating several skin physiological parameters ($StO_2$, $cHb$, $mel$, $BVF$) based on diffuse reflectance data, trained on a fully synthetic Monte Carlo-generated database.
# Required Data
*Based on ChatGPT*
1. **Baseline comparisons**
    - XGBoost vs Random Forest vs MLP vs linear/PLSR baseline vs CNN vs ANN.
    - Show why XGBoost is the right trade-off.
2. **Sampling ablation**
    - LHS vs linspace vs uniform random vs Sobol/Halton if feasible.
    - Same training budgets: 100, 250, 500, 1000, 2000, etc.
3. **Robust validation**
    - train on clean simulations,
    - test on noisy / perturbed simulations,
    - include spectral noise, calibration bias, and geometric mismatch.
4. **Parameter-wise analysis**
    - MAE/RMSE/R² per target,
    - error by physiological range,
    - confusion/correlation between recovered parameters.
5. **Explainability**
    - SHAP by wavelength,
    - compare important regions with known optical absorbers.
6. **Uncertainty**
    - ensemble XGBoost or quantile models.
7. **Domain shift analysis**
    - train on one prior, test on shifted priors,
    - vary layer thickness, scattering assumptions, refractive indices, anisotropy, detector response.
8. **Synthetic-to-physical bridge**
    - validate on tissue phantoms or calibrated benchtop measurements,
    - even a small phantom dataset helps a lot.
9. **Identifiability study**
    - local sensitivity analysis,
    - Jacobian-style perturbation analysis,
    - pairwise parameter ambiguity maps,
    - posterior-like uncertainty over inverse solutions.
10. **Clinical realism**
    - constrain parameter ranges to literature-backed human skin values,
    - justify wavelength range and source-detector geometry.

*Point 8* might be hard to accomplish in the short-term. It's not that it's impossible, really, especially considering that we're already trying to create a physical optical phantom of the skin with the project, but if I want to move as fast as possible it might be best to focus on the other aspects of the article for now.
# Questions to answer
- Why XGBoost and not a physics-informed inverse model?
- Why these four parameters specifically?
- How realistic are the skin priors?
- How sensitive are results to the assumed optical model?
- Can different parameter combinations produce indistinguishable spectra?
- Does LHS still help when measurement noise is added?
- How do you know the model is not overfitting simulator bias?
- What happens on out-of-distribution spectra?
- Are the wavelength regions used by the model physiologically plausible?