clear; clc; 
data = "shopping_behavior_updated.csv";

%% 1) Load
T = readtable(data, "VariableNamingRule","preserve");

%% 2) Remove ID 
if any(strcmp(T.Properties.VariableNames, "Customer ID"))
    T = removevars(T, "Customer ID");
end

%% 3) Separate purchase amount
targetName = "Purchase Amount (USD)";
y = T.(targetName);
T = removevars(T, targetName);

%% 4) Define numeric vars 
numericVars = ["Age", "Review Rating", "Previous Purchases"];
numericVars = numericVars(ismember(numericVars, string(T.Properties.VariableNames)));

%% 5) Convert non-numeric to categorical
for i = 1:width(T)
    v = string(T.Properties.VariableNames{i});
    if ~ismember(v, numericVars)
        if ~iscategorical(T.(v))
            T.(v) = categorical(T.(v));
        end
    end
end

%% 6) Build X: numeric (RAW for now) + categorical (one-hot, drop first level)

if ~isempty(numericVars)
    X_num_raw = T{:, numericVars}; 
else
    X_num_raw = [];
end

% Categorical block
categoricalVars = setdiff(string(T.Properties.VariableNames), numericVars);
X_cat = [];
catFeatureNames = strings(0);

for k = 1:numel(categoricalVars)
    varName = categoricalVars(k);
    c = categorical(T.(varName));
    D = dummyvar(c);
    levels = categories(c);

    % drop first level
    D = D(:, 2:end);
    levels = levels(2:end);

    X_cat = [X_cat, D]; 

    for j = 1:numel(levels)
        catFeatureNames(end+1) = varName + "_" + string(levels{j}); 
    end
end

% Concatenate RAW X for splitting (numeric raw + categorical one-hot)
X_raw = [X_num_raw, X_cat];

% Feature names
featureNames = strings(0);
if ~isempty(numericVars)
    featureNames = [featureNames, numericVars];
end
featureNames = [featureNames, catFeatureNames];

%% 7) Target definitions
% Target B: 3-class Low / Mid / High
p33 = prctile(y, 33);
p66 = prctile(y, 66);

y_class3 = zeros(size(y));
y_class3(y > p33 & y < p66) = 1;
y_class3(y >= p66) = 2;

% Target C: Very High vs Rest 
p90 = prctile(y, 90);
y_classVH = double(y >= p90);

%% 8) Splits

% Target B 
cvTest3  = cvpartition(y_class3, "Holdout", 0.15);
idxTest3 = test(cvTest3);
idxRest3 = training(cvTest3);

cvVal3      = cvpartition(y_class3(idxRest3), "Holdout", 0.1765); % 0.15/0.85
idxVal3_r   = test(cvVal3);
idxTrain3_r = training(cvVal3);

idxRest3_list = find(idxRest3);
idxVal3   = false(size(y_class3));
idxTrain3 = false(size(y_class3));
idxVal3(idxRest3_list(idxVal3_r))     = true;
idxTrain3(idxRest3_list(idxTrain3_r)) = true;

% Target C
cvTestVH  = cvpartition(y_classVH, "Holdout", 0.15);
idxTestVH = test(cvTestVH);
idxRestVH = training(cvTestVH);

cvValVH      = cvpartition(y_classVH(idxRestVH), "Holdout", 0.1765);
idxValVH_r   = test(cvValVH);
idxTrainVH_r = training(cvValVH);

idxRestVH_list = find(idxRestVH);
idxValVH   = false(size(y_classVH));
idxTrainVH = false(size(y_classVH));
idxValVH(idxRestVH_list(idxValVH_r))       = true;
idxTrainVH(idxRestVH_list(idxTrainVH_r))   = true;

%% 8.5) Normalize numeric columns 
nNum = numel(numericVars);


normalizeBlock = @(X, mu, sig) (X - mu) ./ sig;

% Target B 
X_train_3_raw = X_raw(idxTrain3,:);
X_val_3_raw   = X_raw(idxVal3,:);
X_test_3_raw  = X_raw(idxTest3,:);

if nNum > 0
    mu3  = mean(X_train_3_raw(:,1:nNum), 1);
    sig3 = std(X_train_3_raw(:,1:nNum), 0, 1);
    sig3(sig3==0) = 1; % safety

    X_train_3 = X_train_3_raw;
    X_val_3   = X_val_3_raw;
    X_test_3  = X_test_3_raw;

    X_train_3(:,1:nNum) = normalizeBlock(X_train_3_raw(:,1:nNum), mu3, sig3);
    X_val_3(:,1:nNum)   = normalizeBlock(X_val_3_raw(:,1:nNum),   mu3, sig3);
    X_test_3(:,1:nNum)  = normalizeBlock(X_test_3_raw(:,1:nNum),  mu3, sig3);
else
    X_train_3 = X_train_3_raw; X_val_3 = X_val_3_raw; X_test_3 = X_test_3_raw;
    mu3 = []; sig3 = [];
end

y_train_3 = y_class3(idxTrain3);
y_val_3   = y_class3(idxVal3);
y_test_3  = y_class3(idxTest3);

% Target C
X_train_VH_raw = X_raw(idxTrainVH,:);
X_val_VH_raw   = X_raw(idxValVH,:);
X_test_VH_raw  = X_raw(idxTestVH,:);

if nNum > 0
    muVH  = mean(X_train_VH_raw(:,1:nNum), 1);
    sigVH = std(X_train_VH_raw(:,1:nNum), 0, 1);
    sigVH(sigVH==0) = 1;

    X_train_VH = X_train_VH_raw;
    X_val_VH   = X_val_VH_raw;
    X_test_VH  = X_test_VH_raw;

    X_train_VH(:,1:nNum) = normalizeBlock(X_train_VH_raw(:,1:nNum), muVH, sigVH);
    X_val_VH(:,1:nNum)   = normalizeBlock(X_val_VH_raw(:,1:nNum),   muVH, sigVH);
    X_test_VH(:,1:nNum)  = normalizeBlock(X_test_VH_raw(:,1:nNum),  muVH, sigVH);
else
    X_train_VH = X_train_VH_raw; X_val_VH = X_val_VH_raw; X_test_VH = X_test_VH_raw;
    muVH = []; sigVH = [];
end

y_train_VH = y_classVH(idxTrainVH);
y_val_VH   = y_classVH(idxValVH);
y_test_VH  = y_classVH(idxTestVH);

%% 9) SAVE
save("split_data_targetB_3class.mat", ...
     "X_train_3","y_train_3","X_val_3","y_val_3","X_test_3","y_test_3");

save("split_data_targetC_veryhigh.mat", ...
     "X_train_VH","y_train_VH","X_val_VH","y_val_VH","X_test_VH","y_test_VH");

save("meta_targets.mat", ...
     "featureNames","numericVars","p33","p66","p90", ...
     "mu3","sig3","muVH","sigVH");
