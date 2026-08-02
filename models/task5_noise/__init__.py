"""Task 5 (UAV noise propagation under wind) baselines.

Mirrors the layout of the other task directories. Each module exposes
``train_and_evaluate(cfg, split, held_out_city, seed, out_dir) -> dict``.

Baseline IDs match paper Sec 4.5:

    b5a_iso9613         Still-air free-field (ISO 9613-1 multi-band)
    b5b_still_ray       Still-air ray tracer with binary LOS occlusion
    b5c_unet2d_blind    Wind-blind 2D-UNet on building mask
    b5d_mlp_blind       Wind-blind MLP per ground cell
    b5e_unet3d_aware    Wind-aware 3D-UNet
    b5f_fno_aware       Wind-aware FNO
    b5g_ray_surrogate   Wind-aware ray surrogate (own diffraction + neural residual)
    b5h_ref_ray         Reference solver == the label (is_reference, not scored)

Every module except ``b5h_ref_ray`` produces a genuine prediction: it recomputes
whatever physics it needs from the source geometry and the fluid mask via
``_common``, and never reads a label array (``spl_dba``, ``spl_still``,
``freefield_dba``, ``diff_dba``, ``delta``, ``spl_band``) as prediction input.
``b5h_ref_ray`` is the metric origin, flagged ``is_reference: true`` with NaN
error columns so tables keep it out of the scored block.

The acoustic core lives in ``data.task5_acoustic`` (ISO 9613 absorption,
A-weighting, third-octave bands, occlusion, reflection, wind refraction) and in
``data.task5_diffraction`` (Maekawa barrier diffraction).
"""
