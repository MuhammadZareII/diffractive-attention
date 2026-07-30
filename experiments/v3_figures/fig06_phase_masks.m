function fig06_phase_masks()
% FIG06  The actual phase masks (NEW -- no prior version).
%
%   rows    : B planes 1-3, then A planes 1-3
%   columns : trained-AoA | R1-optimised | radially-averaged spatial spectrum
%   r = 32.
%
% Source: R1_dictionary_design/optimised_masks.mat  (theta_A_r32, theta_B_r32,
%         each 3 x 32 x 32)
%         room_editor/exports/FullD2NN-K3L40-AoA-chamber_fixed-Ap32.mat
%         (theta_1..theta_3, 32 x 32) -- same K = 3 and same 32 x 32 aperture,
%         so the comparison is like-for-like. The A side follows R1's own
%         convention of reusing the stack in reversed layer order.
%
% COLORMAP. Phase is periodic, so a non-cyclic map invents a discontinuity at
% the 0/2pi wrap. MATLAB ships no twilight/phase map, so a cyclic map is built
% here: hue sweeps the full circle while lightness follows a single sin(pi t)
% lobe, which returns exactly to its starting colour at 2pi.
%
% The spectrum column is the point of the figure: the optimised masks hold a
% nearly flat spectrum out to the Nyquist frequency, while the task-trained
% ones fall 2-3 decades within the first few bins. That is the visual
% explanation for coherence 0.94 -> 0.30.
%
% CAPTION NOTE: \color[rgb]{} is a TeX-interpreter command and is NOT valid
% under the latex interpreter -- on the first pass it printed as literal
% source. The two spectra are distinguished by LINE STYLE, which is also
% greyscale-safe, and the caption names the styles rather than the colours.

S = figstyle();
here = fileparts(mfilename('fullpath'));
res  = fullfile(here, '..', '..', '..', 'D2NN LLM', 'paper', 'v3_results');
eng  = fullfile(here, '..', '..');

opt = load(fullfile(res, 'R1_dictionary_design', 'optimised_masks.mat'));
aoa = load(fullfile(eng, 'room_editor', 'exports', ...
                    'FullD2NN-K3L40-AoA-chamber_fixed-Ap32.mat'));

K = 3;  N = 32;  dx = 5.357;  ap = N * dx;      % 171.4 mm

thB_t = zeros(N, N, K);
for k = 1:K, thB_t(:, :, k) = double(aoa.(sprintf('theta_%d', k))); end
thA_t = thB_t(:, :, end:-1:1);
thB_o = permute(double(opt.theta_B_r32), [2 3 1]);
thA_o = permute(double(opt.theta_A_r32), [2 3 1]);

planes = cell(6, 2);  rlab = cell(6, 1);
for k = 1:K
    planes{k, 1}     = thB_t(:, :, k);  planes{k, 2}     = thB_o(:, :, k);
    planes{K + k, 1} = thA_t(:, :, k);  planes{K + k, 2} = thA_o(:, :, k);
    rlab{k}     = sprintf('$B_%d$', k);
    rlab{K + k} = sprintf('$A_%d$', k);
end

cmap = cyclicmap(256);
colhdr = {'trained-AoA', 'optimised'};

f = S.fig(S.W1, 4.2);
W = S.W1;  H = 4.2;
mL = 0.42; mT = 0.30; mB = 0.86; gy = 0.045;
imw = 0.52;  gx1 = 0.05;  gx2 = 0.32;
spw = W - mL - 0.10 - 2*imw - gx1 - gx2;
rowh = (H - mT - mB - 5*gy) / 6;
axIm = gobjects(1, 1);

for i = 1:6
    y0 = H - mT - i*rowh - (i-1)*gy;
    for j = 1:2
        x0 = mL + (j-1)*(imw + gx1);
        ax = axes(f, 'Units', 'normalized', ...
                  'Position', [x0/W, y0/H, imw/W, rowh/H]);
        imagesc(ax, [0 ap], [0 ap], mod(planes{i, j}, 2*pi));
        set(ax, 'CLim', [0 2*pi], 'YDir', 'normal');
        colormap(ax, cmap); axis(ax, 'image');
        set(ax, 'XTick', [], 'YTick', [], 'Box', 'on', 'LineWidth', 0.4);
        if i == 1
            title(ax, colhdr{j}, 'FontName', S.font, ...
                  'FontSize', S.fsAnn, 'FontWeight', 'normal');
            if j == 1, axIm = ax; end
        end
        if j == 1
            text(ax, -0.16, 0.5, rlab{i}, 'Units', 'normalized', ...
                 'Interpreter', 'latex', 'FontSize', S.fsAxis, ...
                 'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle');
        end
    end

    ax = axes(f, 'Units', 'normalized', ...
              'Position', [(mL + 2*imw + gx1 + gx2)/W, y0/H, spw/W, rowh/H]);
    hold(ax, 'on');
    [fr, p_t] = radspec(planes{i, 1}, dx);
    [~,  p_o] = radspec(planes{i, 2}, dx);
    plot(ax, fr, p_t, '--', 'Color', S.col.blue, 'LineWidth', 0.9);
    plot(ax, fr, p_o, '-',  'Color', S.col.red,  'LineWidth', 0.9);
    set(ax, 'YScale', 'log', 'XLim', [0 max(fr)], 'YLim', [1e-4 3]);
    set(ax, 'YTick', [1e-3 1e-1], 'FontSize', S.fsTick - 1);
    if i < 6, set(ax, 'XTickLabel', []); end
    S.ax(ax);
    if i == 6
        xlabel(ax, 'radial spatial freq. [cyc/mm]', 'Interpreter', 'tex', ...
               'FontSize', S.fsAnn);
    end
    if i == 1
        title(ax, 'spectrum', 'FontName', S.font, 'FontSize', S.fsAnn, ...
              'FontWeight', 'normal');
    end
end

cb = colorbar(axIm, 'Location', 'south');
set(cb, 'Units', 'normalized', 'Position', [mL/W, 0.125, (2*imw+gx1)/W, 0.015]);
set(cb, 'Ticks', [0 pi 2*pi], 'TickLabels', {'0', '\pi', '2\pi'}, ...
        'FontName', S.font, 'FontSize', S.fsTick - 1, 'TickDirection', 'out');

% Colourbar label sits BESIDE the bar; underneath it collides with the ticks
% at this figure height.
annotation(f, 'textbox', [(mL + 2*imw + gx1 + 0.05)/W, 0.110, 0.55, 0.04], ...
   'String', 'mask phase [rad]', 'EdgeColor', 'none', 'FontName', S.font, ...
   'FontSize', S.fsAnn, 'VerticalAlignment', 'middle');

% Two explicit lines rather than relying on auto-wrap, which on the first pass
% ran the caption straight through the colourbar tick labels.
annotation(f, 'textbox', [0.03 0.008 0.94 0.075], 'String', ...
   {'aperture 171.4 \times 171.4 mm (32^2 elements at \lambda/2)', ...
    'spectrum: dashed = trained-AoA, solid = optimised'}, ...
   'Interpreter', 'tex', 'EdgeColor', 'none', 'FontName', S.font, ...
   'FontSize', S.fsAnn - 0.5, 'Color', S.col.grey, 'FitBoxToText', 'off', ...
   'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom');

S.export(f, 'fig06_phase_masks');
close(f);
end


% ═══════════════════════════════════════════════════════════════════════
function c = cyclicmap(n)
t   = linspace(0, 1, n)';
hue = t;
sat = 0.85 - 0.35 * sin(pi * t).^2;
val = 0.45 + 0.50 * sin(pi * t);
c = hsv2rgb([hue, sat, val]);
end


function [fr, prof] = radspec(theta, dx)
% Radially averaged power spectrum of the transmission exp(i theta),
% normalised to its own peak. Frequencies in cycles/mm.
N = size(theta, 1);
Fz = fftshift(fft2(exp(1i * theta))) / N;
P  = abs(Fz).^2;
c  = floor(N/2) + 1;
[X, Y] = meshgrid((1:N) - c, (1:N) - c);
R  = sqrt(X.^2 + Y.^2);
df = 1 / (N * dx);
nb = floor(N/2);
prof = zeros(nb, 1);
for k = 1:nb
    m = R >= (k - 1) & R < k;
    prof(k) = mean(P(m));
end
prof = prof / max(prof);
fr = ((1:nb)' - 0.5) * df;
end
