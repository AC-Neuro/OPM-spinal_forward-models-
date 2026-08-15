%% step2_spineEMG_static_coherence_leadfieldChoice.m
% Step 2: Spine-EMG DICS coherence during the static contraction condition.
%
% Compares two spinal forward models:
%   leadfield_type = 'BS'
%   leadfield_type = 'infinite'
%
% This version analyses coherence magnitude during static contraction only.
% It does not test static versus rest and does not use a permutation-based
% coherence-difference analysis.

clear all; close all; clc;

%% =========================================================================
%  USER CONFIG
%% =========================================================================
fieldtrip_path = '/Users/alessandrocurto/Documents/MATLAB/spm/external/fieldtrip';
spm_path       = '/Users/alessandrocurto/Documents/MATLAB/spm';

bsc_path       = '/Volumes/Project_Data_UCL/brainspine-connectivity-master_BS/source';

data_root      = '/Volumes/Project_Data_UCL/participants_data';

save_dir       = '/Volumes/Project_Data_UCL/results_BS_static_leadfield';

geomfile = '/Volumes/Project_Data_UCL/Leadfields_meshes_BS/geometries_experimental_withbrain.mat';

lf_path  = '/Volumes/Project_Data_UCL/Leadfields_meshes_BS/leadfield_experimental_bslaw_experimental.mat';

leadfield_type = 'infinite';   % 'BS' or 'infinite' — choose leadfield source

subs_spine = {'OP00212','OP00213','OP00215','OP00219', ...
              'OP00220','OP00221','OP00224','OP00225','OP00226'};

fband          = [10 35];
lambda         = '10%';
fwhm_mm        = 20;
radius_mm      = 3 * (fwhm_mm / 2.355);


switch leadfield_type
    case 'BS'
        out_suffix = '_static_BS';
        lf_label   = 'BS';
    case 'infinite'
        out_suffix = '_static_infinite';
        lf_label   = 'Infinite';
    otherwise
        error('leadfield_type must be ''BS'' or ''infinite''.');
end


%% =========================================================================
%  SETUP
%% =========================================================================
addpath(bsc_path); addpath(spm_path);
spm('defaults','EEG');
addpath(fieldtrip_path);
ft_defaults;

if ~exist(save_dir,'dir'), mkdir(save_dir); end
fig_dir = fullfile(save_dir, 'figures');
if ~exist(fig_dir,'dir'), mkdir(fig_dir); end

%% =========================================================================
%  LOAD GEOMETRY
%% =========================================================================
fprintf('Loading geometry...\n');
geom_exp = load(geomfile);

sources_cent = geom_exp.sources_cent;
mesh_torso   = geom_exp.mesh_torso;
mesh_wm      = geom_exp.mesh_wm;
mesh_bone    = geom_exp.mesh_bone;
mesh_lungs   = geom_exp.mesh_lungs;
mesh_heart   = geom_exp.mesh_heart;
mesh_brain = geom_exp.mesh_brain;

mesh_wm.unit = 'mm';

nsourcepoints = size(sources_cent.pos, 1);
fprintf('  Source space: %d points\n', nsourcepoints);

%% =========================================================================
%  BUILD SMOOTHER ONCE
%% =========================================================================
fprintf('Building Gaussian smoother (FWHM=%d mm)...\n', fwhm_mm);
Wsm = make_gaussian_smoother(sources_cent.pos, fwhm_mm, radius_mm);
nnz_per_row = full(sum(Wsm > 0, 2));
selfw       = full(diag(Wsm));
fprintf('  Neighbours/row: median %.1f (min %d, max %d)\n', ...
    median(nnz_per_row), min(nnz_per_row), max(nnz_per_row));
fprintf('  Self-weight:    median %.3f (min %.3f, max %.3f)\n\n', ...
    median(selfw), min(selfw), max(selfw));

%% =========================================================================
%  COLOURMAP
%% =========================================================================
ncol     = 256;
addpath(fullfile(fieldtrip_path,'external','matplotlib'));
cmap_hot = [[0.92 0.92 0.92]; flipud(magma(ncol-1))];

%% =========================================================================
%  SUBJECT LOOP
%% =========================================================================
subjResults = struct();

for ss = 1:length(subs_spine)
    sub = subs_spine{ss};
    fprintf('\n========================================\n');
    fprintf('  Subject %s (%d/%d)\n', sub, ss, length(subs_spine));
    fprintf('========================================\n');
    t_sub = tic;

    %% Load data
    run = '001'; if strcmp(sub,'OP00224'), run = '002'; end
    datafile = fullfile(data_root, ['sub-' sub], 'ses-001', 'meg', ...
        sprintf('pmergedoe1000mspddfflo45hi45hfcstatic_%s_array1.mat', run));

    D       = spm_eeg_load(datafile);
    grad_mm = D.sensors('MEG');
    ftdat   = spm2fieldtrip(D);

    % Remove bad channels
    badchans = D.chanlabels(D.badchannels);
    cfg = []; cfg.channel = setdiff(ftdat.label, badchans);
    ftdat = ft_selectdata(cfg, ftdat);

    % Rectify EMG
    cfg = []; cfg.rectify = 'yes'; cfg.channel = 'EXG1';
    ftdatr = ft_preprocessing(cfg, ftdat);
    for k = 1:length(ftdat.trial)
        ftdat.trial{k}(end,:) = ftdatr.trial{k};
    end

%% Volume conductor
% Infinite homogeneous conductor used as the DICS head model.
% For leadfield_type = 'infinite', it is also used to calculate the leadfield.
    cfg = []; cfg.method = 'infinite'; cfg.siunits = 1;
    cfg.grad = grad_mm; cfg.conductivity = 1;
    dummyvol = ft_prepare_headmodel(cfg, mesh_torso);

    %% Build leadfield — label-based matching (shared by both leadfield types)
    fprintf('  Building leadfield (%s)...\n', lf_label);
    data_meg_labels = ftdat.label(~strcmp(ftdat.label,'EXG1'));

    switch leadfield_type
        case 'BS'
            lf_data = load(lf_path);
            lf_raw  = lf_data.leadfield_bs;

            [common_labels,idx_lf] = intersect(lf_raw.label, data_meg_labels, 'stable');
            fprintf('  Data MEG: %d  |  LF: %d  |  Matched: %d\n', ...
                numel(data_meg_labels), numel(lf_raw.label), numel(common_labels));
            if numel(common_labels) < numel(data_meg_labels)
                fprintf('  WARNING: %d channels not in leadfield\n', ...
                    numel(data_meg_labels) - numel(common_labels));
            end

            Lf        = lf_raw;
            Lf.label  = common_labels;
            Lf.pos    = sources_cent.pos;
            Lf.inside = ones(nsourcepoints, 1);
            for i = 1:numel(lf_raw.leadfield)
                if ~isempty(lf_raw.leadfield{i})
                    Lf.leadfield{i} = lf_raw.leadfield{i}(idx_lf, :);
                end
            end

        case 'infinite'
            [common_labels, ~] = intersect(grad_mm.label, data_meg_labels, 'stable');
            fprintf('  Data MEG: %d  |  Grad: %d  |  Matched: %d\n', ...
                numel(data_meg_labels), numel(grad_mm.label), numel(common_labels));
            if numel(common_labels) < numel(data_meg_labels)
                fprintf('  WARNING: %d channels not in grad\n', ...
                    numel(data_meg_labels) - numel(common_labels));
            end

            cfg_lf                  = [];
            cfg_lf.grad             = grad_mm;
            cfg_lf.headmodel        = dummyvol;
            cfg_lf.sourcemodel.pos  = sources_cent.pos;
            cfg_lf.sourcemodel.unit = sources_cent.unit;
            cfg_lf.channel          = common_labels;
            cfg_lf.reducerank       = 'no';
            cfg_lf.normalize        = 'no';
            lf_ft = ft_prepare_leadfield(cfg_lf);

            Lf           = [];
            Lf.label     = common_labels;
            Lf.pos       = sources_cent.pos;
            Lf.inside    = ones(nsourcepoints, 1);
            Lf.leadfield = lf_ft.leadfield;
    end

    if isempty(common_labels)
    error('No MEG channels matched the %s leadfield for subject %s.', ...
        lf_label, sub);
end

    %% Frequency data
    cfg_fr  = []; cfg_fr.output = 'powandcsd'; cfg_fr.method = 'mtmfft';
    cfg_fr.foilim = fband; cfg_fr.tapsmofrq = 1; cfg_fr.keeptrials = 'yes';
    cfg_av  = []; cfg_av.avgoverfreq = 'yes';
    cfg_sel = []; cfg_sel.channel = [Lf.label; {'EXG1'}];

    freqdat_tr = ft_freqanalysis(cfg_fr, ftdat);
    freqdat_tr = ft_selectdata(cfg_av, freqdat_tr);

    trialinfo = ftdat.trialinfo;
statidx = find(trialinfo == 1);
nTrials = numel(statidx);
if nTrials == 0
    error('No static trials found for subject %s.', sub);
end

fprintf('  Number of static trials: %d\n', nTrials);

cfg = [];
cfg.trials = statidx;
statdat = ft_selectdata(cfg, freqdat_tr);

    cfg_fr2 = []; cfg_fr2.output = 'powandcsd'; cfg_fr2.method = 'mtmfft';
    cfg_fr2.foilim = fband; cfg_fr2.tapsmofrq = 1; cfg_fr2.keeptrials = 'no';
    freqdat = ft_freqanalysis(cfg_fr2, ftdat);
    cfg_av2 = []; cfg_av2.avgoverfreq = 'yes';
    freqdat = ft_selectdata(cfg_av2, freqdat);

statdat = ft_selectdata(cfg_sel, statdat);
freqdat = ft_selectdata(cfg_sel, freqdat);

    %% Sourcemodel
    sourcemodel           = [];
    sourcemodel.pos       = Lf.pos;
    sourcemodel.unit      = 'mm';
    sourcemodel.inside    = logical(Lf.inside);
    sourcemodel.leadfield = Lf.leadfield;
    sourcemodel.label     = Lf.label;

    %% Common spatial filter
    fprintf('  Computing common spatial filter...\n');
    cfg_dics                 = [];
    cfg_dics.sourcemodel     = sourcemodel;
    cfg_dics.headmodel       = dummyvol;
    cfg_dics.dics.keepfilter = 'yes';
    cfg_dics.dics.lambda     = lambda;
    cfg_dics.method          = 'dics';
    cfg_dics.refchan         = 'EXG1';
    coh_source = ft_sourceanalysis(cfg_dics, freqdat);

  
%% Static-condition coherence using the common spatial filter
fprintf('  Computing static-condition coherence...\n');

cfg_static                    = [];
cfg_static.sourcemodel        = sourcemodel;
cfg_static.headmodel          = dummyvol;
cfg_static.dics.filter        = coh_source.avg.filter;
cfg_static.dics.lambda        = lambda;
cfg_static.method             = 'dics';
cfg_static.refchan            = 'EXG1';

source_static = ft_sourceanalysis(cfg_static, statdat);

%% Extract static-condition coherence
coh_static = source_static.avg.coh;
coh_static = coh_static(:);

%% Smooth static coherence
coh_static = Wsm * coh_static;

%% Clean static coherence values
coh_static_plot = coh_static;
coh_static_plot(~isfinite(coh_static_plot)) = 0;
coh_static_plot = max(0, min(1, coh_static_plot));

%% Static coherence peak
[peak_val, peak_idx] = max(coh_static_plot);

fprintf('  Peak static coherence: %.6f at y=%.1f mm (source %d)\n', ...
    peak_val, sources_cent.pos(peak_idx,2), peak_idx);

fprintf('  Static coherence range: %.6f to %.6f\n', ...
    min(coh_static_plot), max(coh_static_plot));

fprintf('  Subject time: %.1f min\n', toc(t_sub)/60);


   %% Dominant orientation at peak static-coherence source
filters = coh_source.avg.filter;
F_peak  = filters{peak_idx};

if ~isempty(F_peak)
    [U,~,~] = svd(F_peak, 'econ');
    dom_vec = abs(U(:,1));
    subjResults(ss).dom_ori = dom_vec;
else
    subjResults(ss).dom_ori = [nan; nan; nan];
end

  

 %% Interpolate static coherence onto spinal mesh
source_p         = source_static;
source_p.avg.coh = coh_static_plot;

cfg_interp = [];
cfg_interp.parameter = 'coh';
spine_int = ft_sourceinterpolate(cfg_interp, source_p, mesh_wm);

mesh_cut = clip_torso(mesh_torso);

coh_min = min(coh_static_plot);
coh_max = max(coh_static_plot);

if coh_max > coh_min
    clim_spine = [coh_min coh_max];
else
    clim_spine = [0 max(coh_max, eps)];
end

  %% Figure — static spine-EMG coherence with torso
hfig_spine = figure;

cfg_plot = [];
cfg_plot.figure      = 'gcf';
cfg_plot.method      = 'surface';
cfg_plot.funparameter = 'coh';
cfg_plot.funcolormap  = cmap_hot;
cfg_plot.funcolorlim  = clim_spine;
cfg_plot.projmethod   = 'nearest';
cfg_plot.surffile     = mesh_wm;

ft_sourceplot(cfg_plot, spine_int);

view(-250,-1);
camlight;
ax = gca;
ax.FontSize = 14;

hold on;
ft_plot_mesh(mesh_brain, 'facecolor',[0.8 0.3 0.3], ...
    'facealpha',0.07,'edgecolor','none');
ft_plot_mesh(mesh_cut, 'facecolor',[0.3 0.3 0.9], ...
    'facealpha',0.1,'edgecolor','none');
ft_plot_mesh(mesh_bone, 'facecolor',[0.9 0.85 0.7], ...
    'facealpha',0.3,'edgecolor','none');
ft_plot_sens(ftdat.grad,'coilshape','point','coilsize',6);
ft_plot_mesh(mesh_lungs, 'facecolor',[0.8 0.3 0.3], ...
    'facealpha',0.1,'edgecolor','none');
ft_plot_mesh(mesh_heart, 'facecolor',[0.8 0.3 0.3], ...
    'facealpha',0.1,'edgecolor','none');

title(sprintf('%s — static spine-EMG coherence (%s)', ...
    sub, lf_label), 'Interpreter','none');

savefig(hfig_spine, fullfile(fig_dir, ...
    sprintf('step2_sub%s_static_spineEMG_coherence%s.fig', ...
    sub, out_suffix)));

close(hfig_spine);

%% Figure — static coherence mesh only for P1
if ss == 1
    hfig_mesh = figure('Color','w');

    cfg_m = [];
    cfg_m.figure       = 'gcf';
    cfg_m.method       = 'surface';
    cfg_m.funparameter = 'coh';
    cfg_m.funcolormap  = cmap_hot;
    cfg_m.funcolorlim  = clim_spine;
    cfg_m.projmethod   = 'nearest';
    cfg_m.surffile     = mesh_wm;

    ft_sourceplot(cfg_m, spine_int);

    colorbar off;
    view(-250,-1);
    camlight;

    ax = gca;
    ax.FontSize = 14;

    title(sprintf('Participant 1 — static spine-EMG coherence (%s)', ...
        lf_label), ...
        'Interpreter','none', ...
        'FontSize',13);

    % Mark the maximum static-coherence source
    hold on;
    peak_pos = sources_cent.pos(peak_idx,:);

    scatter3(peak_pos(1), peak_pos(2), peak_pos(3)+10, ...
        200, 'p', 'filled', ...
        'MarkerFaceColor',[1 1 0], ...
        'MarkerEdgeColor','k', ...
        'LineWidth',1.5);

    scatter_obj = findobj(gca,'Type','Scatter');
    uistack(scatter_obj,'top');

    savefig(hfig_mesh, fullfile(fig_dir, ...
        sprintf('step2_sub%s_static_spineEMG_meshonly%s.fig', ...
        sub, out_suffix)));

    close(hfig_mesh);
end

 %% Store results
subjResults(ss).subjID      = sub;
subjResults(ss).coh_static  = coh_static_plot;
subjResults(ss).pos         = sources_cent.pos;
subjResults(ss).inside      = sources_cent.inside;
subjResults(ss).peak_idx    = peak_idx;
subjResults(ss).peak_pos    = sources_cent.pos(peak_idx,:);
subjResults(ss).peak_value  = peak_val;
% dom_ori already stored above

save(fullfile(save_dir, ...
    sprintf('subResult_sub%s%s.mat', sub, out_suffix)), ...
    'coh_static_plot', 'peak_idx', 'peak_val');


end

%% Save group results
save(fullfile(save_dir, ...
    ['groupRes_static_spineEMG_' out_suffix '.mat']), ...
    'subjResults');
fprintf('\nAll subjects complete. Running group analysis...\n');

%% =========================================================================
%  GROUP ANALYSIS
%% =========================================================================
run_group_static_coherence( ...
    subjResults, sources_cent, save_dir, ...
    out_suffix, fig_dir, lf_label);

fprintf('\n=== DONE ===\n');

% -------------------------------------------------------------------------
function run_group_static_coherence( ...
    subjResults, sources_cent, save_dir, ...
    out_suffix, fig_dir, lf_label)

nSubjects     = numel(subjResults);
nSourcePoints = size(sources_cent.pos, 1);

%% Collect static coherence from all participants
all_coh_static = nan(nSourcePoints, nSubjects);

for s = 1:nSubjects
    all_coh_static(:,s) = subjResults(s).coh_static(:);
end

%% Cranio-caudal coordinate
cranio_caudal_pos = sources_cent.pos(:,2);
[unique_y, ~, y_group] = unique(cranio_caudal_pos);

%% Collapse source points by cranio-caudal coordinate within each participant
all_coh_by_y = nan(numel(unique_y), nSubjects);

for s = 1:nSubjects
    all_coh_by_y(:,s) = accumarray( ...
        y_group, ...
        all_coh_static(:,s), ...
        [numel(unique_y), 1], ...
        @mean, ...
        nan);
end

%% Group mean and SEM across participants
mean_by_y = mean(all_coh_by_y, 2, 'omitnan');

n_valid_by_y = sum(isfinite(all_coh_by_y), 2);
sem_by_y = std(all_coh_by_y, 0, 2, 'omitnan') ./ sqrt(n_valid_by_y);
sem_by_y(n_valid_by_y == 0) = nan;

%% Sort cranio-caudal positions
[cranio_caudal_sorted, sort_idx] = sort(unique_y);
mean_sorted = mean_by_y(sort_idx);
sem_sorted  = sem_by_y(sort_idx);

%% Group static-coherence line plot
hfig_group = figure('Color','w','Position',[100 100 720 480]);
hold on;

fill([cranio_caudal_sorted; flipud(cranio_caudal_sorted)], ...
     [mean_sorted + sem_sorted; ...
      flipud(mean_sorted - sem_sorted)], ...
     [0.75 0.75 0.75], ...
     'FaceAlpha',0.35, ...
     'EdgeColor','none', ...
     'HandleVisibility','off');

plot(cranio_caudal_sorted, mean_sorted, ...
    'k-', ...
    'LineWidth',2.5);

xlabel('Cranio-caudal position (mm)', 'FontSize',14);
ylabel('Static spine-EMG coherence', 'FontSize',14);

title(sprintf('Group static spine-EMG coherence (%s)', lf_label), ...
    'Interpreter','none', ...
    'FontSize',14);

set(gca,'FontSize',13,'LineWidth',1.1,'TickDir','out');
box off;
grid on;

savefig(hfig_group, fullfile(fig_dir, ...
    ['group_static_spineEMG_coherence' out_suffix '.fig']));

saveas(hfig_group, fullfile(fig_dir, ...
    ['group_static_spineEMG_coherence' out_suffix '.png']));

close(hfig_group);

%% Save values for direct BS-versus-infinite comparison
group_static_results = struct();

group_static_results.lf_label          = lf_label;
group_static_results.subs              = {subjResults.subjID};
group_static_results.cranio_caudal_pos = cranio_caudal_pos;
group_static_results.unique_y          = unique_y;
group_static_results.all_coh_static    = all_coh_static;
group_static_results.all_coh_by_y      = all_coh_by_y;
group_static_results.n_valid_by_y      = n_valid_by_y;
group_static_results.mean_by_y         = mean_by_y;
group_static_results.sem_by_y          = sem_by_y;

save(fullfile(save_dir, ...
    ['group_static_coherence' out_suffix '.mat']), ...
    'group_static_results');

fprintf('  Group static coherence results saved for %s model.\n', ...
    lf_label);

end

% -------------------------------------------------------------------------
function mesh_cut = clip_torso(mesh_torso)
    y = mesh_torso.vertices(:,2);
    keep_vert = y > -200;
    new_idx   = zeros(size(keep_vert));
    new_idx(keep_vert) = 1:sum(keep_vert);
    faces_keep        = all(keep_vert(mesh_torso.faces), 2);
    mesh_cut.vertices = mesh_torso.vertices(keep_vert,:);
    mesh_cut.faces    = new_idx(mesh_torso.faces(faces_keep,:));
    mesh_cut.unit     = mesh_torso.unit;
end

% -------------------------------------------------------------------------
function W = make_gaussian_smoother(pos_mm, fwhm_mm, radius_mm)
    sigma = fwhm_mm / 2.355;
    if nargin < 3 || isempty(radius_mm), radius_mm = 3*sigma; end
    N   = size(pos_mm, 1);
    Mdl = KDTreeSearcher(pos_mm);
    [idx, dist] = rangesearch(Mdl, pos_mm, radius_mm);
    ii = []; jj = []; vv = [];
    for i = 1:N
        j = idx{i}; d = dist{i};
        w = exp(-0.5*(d./sigma).^2);
        ii = [ii; repmat(i,numel(j),1)]; jj = [jj; j(:)]; vv = [vv; w(:)];
    end
    W  = sparse(ii,jj,vv,N,N);
    rs = full(sum(W,2)); rs(rs==0) = 1;
    W  = spdiags(1./rs,0,N,N) * W;
end
