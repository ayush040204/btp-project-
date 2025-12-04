% project_fixed_all_plots.m
% Final script: all plots included + Before-vs-After DRM shaded peak plot
clear; close all; clc;
fprintf('Project (all plots) start...\n');

%% ---------------- Step 1: Load dataset ----------------
fprintf('Step 1: Loading dataset...\n');
opts = detectImportOptions('Niti ayog data.xlsx', 'VariableNamingRule', 'preserve');
data = readtable('Niti ayog data.xlsx', opts);
fprintf('Dataset loaded. Rows: %d\n', height(data));

requiredCols = {'Date', 'Hourly Demand Met (in MW)', 'Year'};
for k = 1:numel(requiredCols)
    if ~ismember(requiredCols{k}, data.Properties.VariableNames)
        error('Required column "%s" not found in table. Update column name or the script.', requiredCols{k});
    end
end

%% ---------------- Step 2: Tariff structure ----------------
fprintf('Step 2: Setting up tariff structure...\n');
hourly_tariff = [603 603 603 603 603 ... % 0-4
                 635 635 635 635 635 ... % 5-9
                 762 762 762 762 762 ... % 10-14
                 635 635 635 ...         % 15-17
                 762 762 762 ...         % 18-20
                 635 ...                 % 21
                 603 603];               % 22-23
if numel(hourly_tariff) ~= 24, error('hourly_tariff must contain 24 elements.'); end

%% ---------------- Step 3: Extract & clean data ----------------
fprintf('Step 3: Extracting date strings and load values...\n');
rawDate = data{:, 'Date'};
if iscell(rawDate)
    dateStrings = string(strtrim(rawDate));
elseif isstring(rawDate)
    dateStrings = strtrim(rawDate);
elseif isdatetime(rawDate)
    dateStrings = string(rawDate);
else
    dateStrings = string(rawDate);
end

load_values = data{:, 'Hourly Demand Met (in MW)'};
if iscell(load_values), load_values = cellfun(@str2double, load_values); end
load_values = double(load_values);
nan_idx = isnan(load_values);
if any(nan_idx)
    fprintf('Note: %d load entries are NaN. Replacing with 0.\n', sum(nan_idx));
    load_values(nan_idx) = 0;
end

rawYear = data{:, 'Year'};
if iscell(rawYear), rawYear = string(strtrim(rawYear)); else rawYear = string(rawYear); end

if numel(dateStrings) ~= numel(load_values) || numel(dateStrings) ~= numel(rawYear)
    error('Date, load_values and Year columns must have same number of rows.');
end

% Combine Year + Date into full string and parse
fprintf('Combining Year + Date and parsing datetimes...\n');
datetimeStrings = strcat(rawYear, "-", dateStrings);
t_all = NaT(size(datetimeStrings));

% Try prioritized formats then fallback
try
    t_try = datetime(datetimeStrings, 'InputFormat', 'yyyy-dd-MMM ha', 'Locale', 'en_US');
    t_all(~isnat(t_try)) = t_try(~isnat(t_try));
catch
end
fmtCandidates = {'yyyy-dd-MMM ha', 'yyyy-dd-MMM hh:mma', 'yyyy-MMM-dd HH:mm', 'dd-MMM yyyy ha', 'dd-MMM ha yyyy'};
for f = 1:length(fmtCandidates)
    mask = isnat(t_all);
    if ~any(mask), break; end
    try
        tmp = datetime(datetimeStrings(mask), 'InputFormat', fmtCandidates{f}, 'Locale', 'en_US');
        t_all(mask) = tmp;
    catch
    end
end
mask = isnat(t_all);
if any(mask)
    try
        tmp = datetime(datetimeStrings(mask), 'Locale', 'en_US');
        t_all(mask) = tmp;
    catch
    end
end

% Remove rows with unparseable datetimes
bad = isnat(t_all);
if any(bad)
    fprintf('Removing %d rows with unparseable datetimes.\n', sum(bad));
    keep = ~bad;
    t_all = t_all(keep);
    load_values = load_values(keep);
    dateStrings = dateStrings(keep);
    rawYear = rawYear(keep);
    data = data(keep, :);
end

% Remove Feb-29 entries
isFeb29 = (month(t_all) == 2 & day(t_all) == 29);
if any(isFeb29)
    fprintf('Removing %d Feb-29 entries (leap-day).\n', sum(isFeb29));
    keep = ~isFeb29;
    t_all = t_all(keep);
    load_values = load_values(keep);
    dateStrings = dateStrings(keep);
    rawYear = rawYear(keep);
    data = data(keep, :);
end

fprintf('After cleaning: %d rows remain. Load range: %.2f - %.2f MW\n', numel(load_values), min(load_values), max(load_values));

%% ---------------- Step 4: Normalize ----------------
fprintf('Step 4: Normalizing data for NN...\n');
load_row = reshape(load_values, 1, []);
[load_norm, ps] = mapminmax(load_row, 0, 1); % scale [0,1]
fprintf('Normalization done. min=%.4f max=%.4f\n', min(load_norm), max(load_norm));

%% ---------------- Step 5: Create input-output pairs ----------------
fprintf('Step 5: Creating input-output pairs (1-step ahead)...\n');
X = load_norm(1:end-1);
Y = load_norm(2:end);
Npairs = size(X,2);
fprintf('Total pairs: %d\n', Npairs);

%% ---------------- Step 6: Train/Test split ----------------
fprintf('Step 6: Splitting into train/test (70:30 time-ordered)...\n');
split_idx = floor(0.7 * Npairs);
if split_idx < 1 || split_idx >= Npairs, error('split_idx out of range.'); end
trainX = X(:, 1:split_idx); trainY = Y(:, 1:split_idx);
testX  = X(:, split_idx+1 : end); testY  = Y(:, split_idx+1 : end);
fprintf('Train: %d, Test: %d samples\n', size(trainX,2), size(testX,2));
start_t_idx = split_idx + 2;
end_t_idx = start_t_idx + size(testY,2) - 1;
if end_t_idx > numel(t_all), error('Timestamp mapping error: not enough timestamps.'); end
test_t = t_all(start_t_idx:end_t_idx);

%% ---------------- Step 7: Train neural network ----------------
fprintf('Step 7: Training neural network (feedforward net)...\n');
net = feedforwardnet(10);
net.trainParam.showWindow = false;
net.trainParam.epochs = 1000;
net.trainParam.goal = 1e-6;
[net, tr] = train(net, trainX, trainY);
fprintf('Training done. Epochs run: %d\n', tr.num_epochs);

%% ---------------- Step 8: Predict & un-normalize ----------------
fprintf('Step 8: Predicting and un-normalizing...\n');
predicted_norm = net(testX);
actual = mapminmax('reverse', testY, ps);
predicted = mapminmax('reverse', predicted_norm, ps);
actual_v = actual(:); predicted_v = predicted(:);

eps_small = 1e-6;
mse = mean((actual_v - predicted_v).^2);
rmse = sqrt(mse);
mae = mean(abs(actual_v - predicted_v));
nonzero = abs(actual_v) > eps_small;
if any(nonzero), mape = mean(abs((actual_v(nonzero) - predicted_v(nonzero)) ./ actual_v(nonzero))) * 100;
else, mape = NaN; end
fprintf('Metrics: MSE=%.4f RMSE=%.4f MAE=%.4f MAPE=%.4f%%\n', mse, rmse, mae, mape);

%% ---------------- Step 9: Hour-of-day & tariffs ----------------
hour_of_day = hour(test_t);
tariffs_for_samples = hourly_tariff(hour_of_day + 1);

%% ---------------- Step 10: Hourly mean forecast ----------------
predicted_hourly_mean = NaN(1,24);
for h = 0:23
    idx = (hour_of_day == h);
    if any(idx), predicted_hourly_mean(h+1) = mean(predicted(idx)); end
end

% Plot 1: Hourly mean predicted (test)
fig1 = figure('Name','Hourly Mean Predicted (Test)','Position',[50 50 900 450]);
plot(0:23, predicted_hourly_mean, '-o', 'LineWidth', 1.8, 'MarkerSize', 8);
xlabel('Hour of Day'); ylabel('Predicted Load (MW)');
title('Hourly Mean Predicted Load (Test)'); grid on; xticks(0:2:23);
saveas(fig1, 'Hourly_Mean_Predicted.png');

%% ---------------- Step 11: Tariff profile ----------------
fig2 = figure('Name','Tariff Profile','Position',[100 100 900 450]);
stairs(0:23, hourly_tariff, '-o', 'LineWidth', 1.8, 'MarkerSize', 6);
xlabel('Hour of Day'); ylabel('Tariff (paise/kWh)');
title('Hourly Time-of-Day Tariff Structure'); grid on; xticks(0:2:23);
ylim([min(hourly_tariff)-20, max(hourly_tariff)+20]);
saveas(fig2, 'Tariff_Profile.png');

%% ---------------- Step 12: Identify true peak ----------------
[peak_val_pred, peak_idx] = max(predicted);
peak_hour = hour_of_day(peak_idx);
fprintf('Peak sample (test): hour=%d, predicted=%.4f MW\n', peak_hour, peak_val_pred);

%% ---------------- Step 13: DRM ----------------
fprintf('Step 13: Applying DRM...\n');
predicted_drm = predicted;
peak_val = max(predicted);
high_load_threshold = 0.9 * peak_val;
low_load_threshold = 0.8 * peak_val;
max_add_per_sample = 0.05 * peak_val;

high_tariff_hours = find(hourly_tariff == 762) - 1;
low_tariff_hours  = find(hourly_tariff == 603) - 1;

high_tariff_indices = find(ismember(hour_of_day, high_tariff_hours));
high_load_indices = high_tariff_indices(predicted(high_tariff_indices) >= high_load_threshold);

low_tariff_indices = find(ismember(hour_of_day, low_tariff_hours));
eligible_low_indices = low_tariff_indices(predicted(low_tariff_indices) < low_load_threshold);

if isempty(high_load_indices)
    fprintf('No high-load samples in high-tariff hours; no DRM applied.\n');
else
    reduction_amount = 0.10 * predicted(high_load_indices);
    total_reduction = sum(reduction_amount);
    predicted_drm(high_load_indices) = predicted(high_load_indices) - reduction_amount;
    if isempty(eligible_low_indices), eligible_low_indices = low_tariff_indices; end
    add_per_sample = min(total_reduction / length(eligible_low_indices), max_add_per_sample);
    total_redistributed = add_per_sample * length(eligible_low_indices);
    predicted_drm(eligible_low_indices) = predicted_drm(eligible_low_indices) + add_per_sample;
    fprintf('Total redistributed due to DRM (MW): %.4f\n', total_redistributed);
end

peak_before = max(predicted); peak_after = max(predicted_drm);
fprintf('Peak before: %.4f MW | Peak after: %.4f MW | Reduction: %.4f MW (%.2f%%)\n', peak_before, peak_after, peak_before-peak_after, 100*(peak_before-peak_after)/peak_before);

%% ---------------- Step 14: Cost calculations ----------------
cost_without_drm = sum(predicted .* tariffs_for_samples) * 10; % Rs
cost_with_drm    = sum(predicted_drm .* tariffs_for_samples) * 10; % Rs
cost_savings = cost_without_drm - cost_with_drm;
if cost_without_drm ~= 0, cost_savings_pct = 100 * cost_savings / cost_without_drm; else cost_savings_pct = NaN; end
fprintf('Cost WITHOUT DRM: Rs %.2f | WITH DRM: Rs %.2f | Savings: Rs %.2f (%.2f%%)\n', cost_without_drm, cost_with_drm, cost_savings, cost_savings_pct);

% Plot 2: Cost comparison bar
fig3 = figure('Name','Cost Comparison','Position',[150 150 800 450]);
bar([1,2], [cost_without_drm, cost_with_drm]);
set(gca, 'XTickLabel', {'Without DRM','With DRM'});
ylabel('Total Cost (Rs)'); title('Total Electricity Cost Comparison'); grid on;
text(1, cost_without_drm*1.02, sprintf('Rs %.2f', cost_without_drm), 'HorizontalAlignment','center');
text(2, cost_with_drm*1.02, sprintf('Rs %.2f', cost_with_drm), 'HorizontalAlignment','center');
saveas(fig3, 'Cost_Comparison.png');

% Plot 3: Peak load comparison bar
fig4 = figure('Name','Peak Load Comparison','Position',[200 200 800 450]);
bar([1,2], [peak_before, peak_after]);
set(gca, 'XTickLabel', {'Without DRM','With DRM'});
ylabel('Peak Load (MW)'); title('Peak Load Comparison'); grid on;
text(1, peak_before*1.02, sprintf('%.2f MW', peak_before), 'HorizontalAlignment','center');
text(2, peak_after*1.02, sprintf('%.2f MW', peak_after), 'HorizontalAlignment','center');
saveas(fig4, 'Peak_Load_Comparison.png');

%% ---------------- Step 15: Predicted vs Actual time series ----------------
fig5 = figure('Name','Predicted vs Actual','Position',[100 100 1200 500]);
plot(test_t, actual_v, 'b-', 'LineWidth', 1.3); hold on;
plot(test_t, predicted_v, 'r--', 'LineWidth', 1.3);
xlabel('Date-Time'); ylabel('Load (MW)');
title('Predicted vs Actual Load (Test Period)');
legend('Actual','Predicted','Location','Best'); grid on;
xtickangle(45);
% Use datetime formatting
ax = gca;
ax.XTickMode = 'auto';
datetick('x','dd-mmm HH:MM','keepticks');
saveas(fig5, 'Predicted_vs_Actual.png');

%% ---------------- Step 16: Load Before vs After DRM (shaded shaved area) ----------------
fprintf('Step 16: Plotting Load Before vs After DRM (shaded shaved area)...\n');
t_plot = test_t(:);
before = predicted(:);
after  = predicted_drm(:);
if numel(t_plot) ~= numel(before) || numel(before) ~= numel(after), error('Length mismatch for before/after plot.'); end

fig6 = figure('Name','Load Before vs After DRM','Position',[200 200 1200 520]);
hold on; grid on;
hBefore = plot(t_plot, before, '-r', 'LineWidth', 1.8);
hAfter  = plot(t_plot, after,  '--b', 'LineWidth', 1.8);

% Shade shaved areas
shade_mask = (before > after);
if any(shade_mask)
    d = diff([0; shade_mask(:); 0]);
    starts = find(d==1);
    ends   = find(d==-1)-1;
    for k = 1:numel(starts)
        idx = starts(k):ends(k);
        x_blk = [t_plot(idx); flipud(t_plot(idx))];
        y_blk = [before(idx); flipud(after(idx))];
        fill(x_blk, y_blk, [0.2 0.8 0.2], 'FaceAlpha', 0.28, 'EdgeColor', 'none');
    end
end

% Peaks and annotations
[peak_before_val, idx_before] = max(before);
[peak_after_val,  idx_after]  = max(after);
plot(t_plot(idx_before), peak_before_val, 'ro', 'MarkerFaceColor', 'r', 'MarkerSize', 8);
plot(t_plot(idx_after),  peak_after_val,  'bo', 'MarkerFaceColor', 'b', 'MarkerSize', 8);
reduction_val = peak_before_val - peak_after_val;
if peak_before_val ~= 0, reduction_pct = 100 * reduction_val / peak_before_val; else reduction_pct = NaN; end
txt_before = sprintf('Peak before: %.2f MW\n(%s)', peak_before_val, datestr(t_plot(idx_before),'dd-mmm HH:MM'));
txt_after  = sprintf('Peak after:  %.2f MW\n(%s)', peak_after_val, datestr(t_plot(idx_after),'dd-mmm HH:MM'));
txt_red    = sprintf('Shaved: %.2f MW (%.2f%%)', reduction_val, reduction_pct);
offsetY = max(before) * 0.03;
text(t_plot(idx_before), peak_before_val + offsetY, txt_before, 'HorizontalAlignment','center', 'BackgroundColor','w', 'EdgeColor','k');
text(t_plot(idx_after),  peak_after_val  - offsetY*2, txt_after,  'HorizontalAlignment','center', 'BackgroundColor','w', 'EdgeColor','k');
mid_idx = round((idx_before + idx_after)/2);
mid_t = t_plot(mid_idx);
text(mid_t, max(before)*0.90, txt_red, 'HorizontalAlignment','center', 'FontWeight','bold', 'BackgroundColor','w', 'EdgeColor','k');

xlabel('Date-Time'); ylabel('Load (MW)');
title('Load Curve: Before DRM (red) vs After DRM (blue) — Shaved peak highlighted');
legend([hBefore hAfter], {'Before DRM','After DRM'}, 'Location','best');
ax = gca; ax.XTickMode = 'auto'; ax.XTickLabelRotation = 35; datetick('x','dd-mmm HH:MM','keepticks');

% Auto-zoom ~10 days around the main shaved peak (clamped to data range)
% If test period is shorter than 10 days, show full test range
zoom_days = 10;              % <-- change this to show more/fewer days
t0 = t_plot(idx_before);     % center time (original peak before DRM)

% desired window
x_min_desired = t0 - days(zoom_days/2);
x_max_desired = t0 + days(zoom_days/2);

% clamp to available data range
x_min = max(t_plot(1), x_min_desired);
x_max = min(t_plot(end),  x_max_desired);

% if clamped window is too small (e.g., dataset shorter than zoom window),
% expand to full data range so plot isn't awkwardly tight
min_window_seconds = days(1); % ensure at least 1 day window
if (x_max - x_min) < min_window_seconds
    x_min = t_plot(1);
    x_max = t_plot(end);
end

xlim([x_min x_max]);


hold off;
saveas(fig6, 'Load_Before_After_DRM.png');
fprintf('Saved shaded before/after plot to Load_Before_After_DRM.png\n');

%% ---------------- Final summary ----------------
fprintf('\n===============================================\n');
fprintf(' FINAL SUMMARY\n');
fprintf('===============================================\n');
fprintf('Prediction performance: RMSE = %.4f MW | MAE = %.4f MW | MAPE = %.4f%%\n', rmse, mae, mape);
fprintf('Cost WITHOUT DRM: Rs %.2f | WITH DRM: Rs %.2f | Savings: Rs %.2f (%.2f%%)\n', cost_without_drm, cost_with_drm, cost_savings, cost_savings_pct);
fprintf('Peak before: %.4f MW | Peak after: %.4f MW | Reduction: %.4f MW (%.2f%%)\n', peak_before, peak_after, peak_before-peak_after, 100*(peak_before-peak_after)/peak_before);
fprintf('All plots saved as PNG in current folder.\n');
fprintf('Project (all plots) completed.\n');
