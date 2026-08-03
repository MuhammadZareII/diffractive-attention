function results = t7_detector_features()
% T7_DETECTOR_FEATURES  Detector-plane quadratic feature capacity screen.
%
% The stored r=32 propagation map B sends the retained input basis to the
% 32x32 aperture.  Detector patch p therefore exposes
%
%       G_p = B^H W_p B,
%
% a Hermitian PSD form.  This script groups the aperture into several patch
% banks, measures the singular spectrum of [vec(G_1),...,vec(G_P)], and fits
% the Hermitian part of the PCA-compressed BERT-tiny score operator using real
% signed detector weights.  The calculation is a reduced-basis reachability
% screen; it does not model detector noise or a dual-port directed-score bank.

here = fileparts(mfilename('fullpath'));
repo = fileparts(fileparts(here));
ab_file = fullfile(repo, 'results', 'v3_results', 'X3_memory_block', 'AB_export.mat');
target_file = fullfile(repo, 'results', 'codesign', 'T6_native_primitives', 'target_score_r32.mat');
outdir = fullfile(repo, 'results', 'codesign', 'T7_detector_features');
if ~exist(outdir, 'dir'), mkdir(outdir); end

ab = load(ab_file);
tg = load(target_file);
Gtarget = tg.target_hermitian_r32;
families = {'trained', 'random', 'optimised'};
Bmaps = {ab.B_r32, ab.B_r32_random, ab.B_r32_optimised};
nside_list = [1 2 4 8 10 16 32];

rows = table();
specrows = table();
validation = struct('max_hermitian_error', 0, 'max_partition_error', 0, ...
                    'nested_residual_monotone', true);

for ifam = 1:numel(families)
    fam = families{ifam};
    B = Bmaps{ifam};
    if ~isequal(size(B), [1024 32])
        error('T7:shape', 'Expected B to be 1024x32 for %s.', fam);
    end
    residual_nested = [];
    for ns = nside_list
        labels = patch_labels(32, ns);
        P = ns^2;
        D = complex(zeros(32^2, P));
        Gsum = complex(zeros(32));
        max_herr = 0;
        for p = 1:P
            idx = find(labels == p);
            Gp = B(idx, :)' * B(idx, :);
            max_herr = max(max_herr, norm(Gp - Gp', 'fro') / max(norm(Gp, 'fro'), eps));
            D(:, p) = Gp(:);
            Gsum = Gsum + Gp;
        end
        part_err = norm(Gsum - B' * B, 'fro') / norm(B' * B, 'fro');
        validation.max_hermitian_error = max(validation.max_hermitian_error, max_herr);
        validation.max_partition_error = max(validation.max_partition_error, part_err);

        % Real signed weights acting on Hermitian forms.  The imaginary part
        % carries the skew-symmetric component of a complex Hermitian matrix.
        Dr = [real(D); imag(D)];
        gr = [real(Gtarget(:)); imag(Gtarget(:))];
        s = svd(Dr, 'econ');
        e = s.^2;
        ce = cumsum(e) / sum(e);
        k90 = find(ce >= 0.90, 1);
        k95 = find(ce >= 0.95, 1);
        k99 = find(ce >= 0.99, 1);
        pr = sum(e)^2 / sum(e.^2);
        r30 = sum(s / s(1) >= 10^(-30/20));

        alpha = Dr \ gr;
        residual = norm(Dr * alpha - gr) / norm(gr);
        numerical_rank = rank(Dr, max(size(Dr)) * eps(s(1)));
        if numerical_rank > P
            error('T7:rank', 'Dictionary rank exceeds detector count.');
        end

        newrow = table(string(fam), ns, P, numerical_rank, pr, k90, k95, k99, ...
            r30, residual, part_err, max_herr, ...
            'VariableNames', {'family','patches_per_side','detector_count', ...
            'numerical_rank','participation_ratio','K90','K95','K99', ...
            'rank_above_minus30dB','target_relative_error','partition_error', ...
            'max_hermitian_error'});
        rows = [rows; newrow]; %#ok<AGROW>

        if ns == 10
            ss = s / s(1);
            tmp = table(repmat(string(fam), numel(ss), 1), (1:numel(ss))', ss, ...
                'VariableNames', {'family','index','relative_singular_value'});
            specrows = [specrows; tmp]; %#ok<AGROW>
        end
        if ismember(ns, [1 2 4 8 16 32])
            residual_nested(end+1) = residual; %#ok<AGROW>
        end
    end
    if any(diff(residual_nested) > 5e-10)
        validation.nested_residual_monotone = false;
    end
end

if validation.max_hermitian_error > 1e-12 || validation.max_partition_error > 1e-12
    error('T7:validation', 'Detector-form construction failed its invariants.');
end
if ~validation.nested_residual_monotone
    error('T7:validation', 'Nested patch refinement increased least-squares error.');
end

writetable(rows, fullfile(outdir, 'data.csv'));
writetable(specrows, fullfile(outdir, 'spectrum_10x10.csv'));

sel = rows.family == "trained" & rows.patches_per_side == 10;
headline = table2struct(rows(sel, :));
summary = struct('experiment', 'T7_detector_features', 'status', 'ran', ...
    'source_operator', ab_file, 'target_operator', target_file, ...
    'r', 32, 'aperture_cells', 1024, 'headline_trained_10x10', headline, ...
    'validation', validation, ...
    'interpretation', ['Each detector is retained as a separate quadratic ' ...
    'feature. Effective dimension is measured from the reachable-form ' ...
    'dictionary, while target_relative_error is the best real signed fit to ' ...
    'the Hermitian part of the fixed-PCA BERT score operator.']);
fid = fopen(fullfile(outdir, 'summary.json'), 'w');
fprintf(fid, '%s\n', jsonencode(summary, PrettyPrint=true));
fclose(fid);

disp(rows);
fprintf('[T7] validation: Hermitian %.2e, partition %.2e, nested monotone %d\n', ...
    validation.max_hermitian_error, validation.max_partition_error, ...
    validation.nested_residual_monotone);
results = summary;
end


function labels = patch_labels(N, nside)
% Nearly equal rectangular bins, including the requested 10x10 bank on 32x32.
q = floor((0:N-1) * nside / N) + 1;
[cc, rr] = meshgrid(q, q);
labels = rr + (cc - 1) * nside;
labels = labels(:);
end
