function E_out = v3_stack_forward(E_in32, thetas, phase_scale, L_mm, dx_mm, lambda_mm, GRID)
% V3_STACK_FORWARD  K-layer fixed mask stack evaluated at an arbitrary
% wavelength, using the engine's own ASM kernel.
%
%   E_out = v3_stack_forward(E_in32, thetas, phase_scale, L_mm, dx_mm, lambda_mm, GRID)
%
%   E_in32      : (32x32) complex input field at the stack's first mask plane
%   thetas      : (32 x 32 x K) real design phases at the CENTRE frequency
%   phase_scale : (32 x 32 x K) real multiplier applied to `thetas` to give the
%                 realised phase at this frequency. This is where mask
%                 dispersion enters -- see run_X2_cross_frequency.m for the
%                 three models. Pass ones(...) for a frequency-independent mask.
%   L_mm        : inter-layer spacing (also last-layer -> output-plane hop)
%   lambda_mm   : wavelength AT THIS FREQUENCY (this is what makes propagation
%                 frequency-dependent)
%   GRID        : embedding grid side in elements
%
% CONVENTION (stated explicitly because the engine has two).
% The aperture is embedded in a GRID x GRID zero field; each mask multiplies
% only the central 32x32; ASM propagation carries the FULL GRID x GRID field
% between planes; the final hop propagates first and crops to 32x32 last.
% This is the PHYSICS_FIX_PLAN.md F11 "unhoused device" convention used by
% FullFieldD2NN -- NOT d2nn_forward_new.m's Ap32 crop-first last hop, which is
% correct only for a device inside an enclosure that physically stops
% off-aperture energy. v3's programmable plane sits in an open relay between
% two stacks, so energy diffracting outside the 32x32 on the last hop really
% does return; propagate-then-crop is the right model here.
%
% The embedding grid is larger than asm_propagate's own pad_factor=2 would
% give for a bare 32x32 call, to keep wrap-around well below the diffraction
% spread lambda*z/D at the distances used. The kernel itself is unmodified.

N  = size(E_in32, 1);
K  = size(thetas, 3);
r0 = floor((GRID - N) / 2) + 1;  r1 = r0 + N - 1;

field = complex(zeros(GRID, GRID));
field(r0:r1, r0:r1) = E_in32;

for k = 1:K
    th = thetas(:, :, k) .* phase_scale(:, :, k);
    field(r0:r1, r0:r1) = field(r0:r1, r0:r1) .* exp(1j * th);
    field = asm_propagate(field, L_mm, dx_mm, lambda_mm);
end

E_out = field(r0:r1, r0:r1);
end
