
clear; clc;
rng(1);

%% SETTINGS
DATA = "shopping_behavior_updated.csv";

percentilesToTry = [80 85];     
mfCandidates = [2 3];           
epochs = 80;
betaF = 0.5;                     
mfType = "gaussmf";

%% 1) LOAD
T = readtable(DATA, "VariableNamingRule","preserve");

if any(strcmp(T.Properties.VariableNames, "Customer ID"))
    T = removevars(T, "Customer ID");
end

targetName = "Purchase Amount (USD)";
y = T.(targetName);
T = removevars(T, targetName);

vars = string(T.Properties.VariableNames);

%% 2) NUMERIC VARS 
candNumeric = ["Age", "Review Rating", "Previous Purchases", "Item Price", "Discount"];
numericVars = candNumeric(ismember(candNumeric, vars));

X_num = [];
numNames = strings(0);

for v = numericVars
    col = T.(v);
    if ~isnumeric(col)
        col = str2double(string(col));
    end
    X_num = [X_num, col]; 
    numNames(end+1) = v; 
end

%% 3) FEATURE ENGINEERING
hasPrice = any(numNames == "Item Price");
hasDisc  = any(numNames == "Discount");

if hasPrice && hasDisc
    price = X_num(:, numNames == "Item Price");
    disc  = X_num(:, numNames == "Discount");

    price_after_discount = price - disc;
    discount_ratio = disc ./ max(price, eps);
    is_discounted = double(disc > 0);

    X_num = [X_num, price_after_discount, discount_ratio, is_discounted];
    numNames = [numNames, "PriceAfterDiscount", "DiscountRatio", "IsDiscounted"];
end

%% 4) IMPUTE NaNs 
if any(isnan(X_num), "all")
    for j = 1:size(X_num,2)
        col = X_num(:,j);
        med = median(col(~isnan(col)));
        col(isnan(col)) = med;
        X_num(:,j) = col;
    end
end
if any(isnan(y))
    y(isnan(y)) = median(y(~isnan(y)));
end

%% 5) DEFINE FEATURE SETS TO TRY 

idxAge   = find(numNames=="Age");
idxRate  = find(numNames=="Review Rating");
idxPrev  = find(numNames=="Previous Purchases");
idxPrice = find(numNames=="Item Price");
idxDisc  = find(numNames=="Discount");
idxPAD   = find(numNames=="PriceAfterDiscount");
idxDR    = find(numNames=="DiscountRatio");
idxID    = find(numNames=="IsDiscounted");

% Candidate subsets (keep them small to avoid rule explosion)
featureSets = {
    unique([idxPrice idxDisc idxPAD idxDR idxID])                        
    unique([idxPrice idxDisc idxPAD idxDR idxID idxPrev])                 
    unique([idxPrice idxDisc idxPAD idxDR idxID idxPrev idxRate])        
    unique([idxPrice idxDisc idxPAD idxDR idxID idxPrev idxRate idxAge])  
};

featureSetNames = [
    "Price-focused"
    "Price+Previous"
    "Price+Prev+Rating"
    "All(+Age)"
];

%% 6) SEARCH BEST CONFIG BY VALIDATION AUPRC
best.auprcVal = -inf;

for p = percentilesToTry
    % Binary label for evaluation
    thr = prctile(y, p);
    y_bin = double(y >= thr);

    % Stratified split 70/15/15
    cvTest = cvpartition(y_bin, "Holdout", 0.15);
    idxTest = test(cvTest);
    idxRest = training(cvTest);

    cvVal = cvpartition(y_bin(idxRest), "Holdout", 0.1765);
    idxVal_r   = test(cvVal);
    idxTrain_r = training(cvVal);

    idxRestList = find(idxRest);
    idxVal = false(size(y_bin));
    idxTrain = false(size(y_bin));
    idxVal(idxRestList(idxVal_r))     = true;
    idxTrain(idxRestList(idxTrain_r)) = true;

    % Continuous target for regression
    ytr_cont = y(idxTrain);
    yva_cont = y(idxVal);
    yte_cont = y(idxTest);

    ytr_bin = y_bin(idxTrain);
    yva_bin = y_bin(idxVal);
    yte_bin = y_bin(idxTest);

    for sIdx = 1:numel(featureSets)
        featIdx = featureSets{sIdx};
        featIdx = featIdx(~isnan(featIdx) & featIdx>0);

        if isempty(featIdx)
            continue
        end

        Xtr_raw = X_num(idxTrain, featIdx);
        Xva_raw = X_num(idxVal, featIdx);
        Xte_raw = X_num(idxTest, featIdx);

        % Normalize X using TRAIN only
        mu = mean(Xtr_raw, 1);
        sig = std(Xtr_raw, 0, 1);
        sig(sig==0) = 1;

        Xtr = (Xtr_raw - mu) ./ sig;
        Xva = (Xva_raw - mu) ./ sig;
        Xte = (Xte_raw - mu) ./ sig;

        % Normalize y (regression) using TRAIN only
        y_mu = mean(ytr_cont);
        y_sig = std(ytr_cont);
        if y_sig == 0, y_sig = 1; end

        ytr = (ytr_cont - y_mu) / y_sig;
        yva = (yva_cont - y_mu) / y_sig;
        yte = (yte_cont - y_mu) / y_sig;

        for m = mfCandidates
            % Build and train ANFIS regressor
            fis0 = genfis1([Xtr ytr], m, mfType, "linear");

            opt = anfisOptions;
            opt.InitialFIS = fis0;
            opt.EpochNumber = epochs;
            opt.ValidationData = [Xva yva];

            [fis, trErr, ~, chkFis, chkErr] = anfis([Xtr ytr], opt);

            if ~isempty(chkFis)
                fisUse = chkFis;
            else
                fisUse = fis;
            end

            % Validation scores for ranking 
            sVal = evalfis(fisUse, Xva);

            auprcVal = auprc_from_scores(yva_bin, sVal);

            if ~isnan(auprcVal) && auprcVal > best.auprcVal
                best.auprcVal = auprcVal;
                best.percentile = p;
                best.featureSet = featureSetNames(sIdx);
                best.featIdx = featIdx;
                best.mf = m;
                best.fis = fisUse;

                best.muX = mu; best.sigX = sig;
                best.y_mu = y_mu; best.y_sig = y_sig;

                best.idxTrain = idxTrain;
                best.idxVal = idxVal;
                best.idxTest = idxTest;

                best.ytr_bin = ytr_bin;
                best.yva_bin = yva_bin;
                best.yte_bin = yte_bin;

                best.Xtr = Xtr; best.Xva = Xva; best.Xte = Xte;
                best.ytr = ytr; best.yva = yva; best.yte = yte;

                best.trErr = trErr; best.chkErr = chkErr;
            end
        end
    end
end

%% 7) THRESHOLD TUNING ON VALIDATION 
sVal = evalfis(best.fis, best.Xva);
ths = linspace(min(sVal), max(sVal), 500);

bestTh = ths(1);
bestFb = -inf;

for t = ths
    yhat = double(sVal >= t);
    Fb = fbeta_binary(best.yva_bin, yhat, betaF);
    if Fb > bestFb
        bestFb = Fb;
        bestTh = t;
    end
end

%% 8) TEST EVALUATION PR CURVE AUPRC
sTest = evalfis(best.fis, best.Xte);
yhatTest = double(sTest >= bestTh);

accuracy  = mean(yhatTest == best.yte_bin);
precision = precision_binary(best.yte_bin, yhatTest);
recall    = recall_binary(best.yte_bin, yhatTest);
F1        = fbeta_binary(best.yte_bin, yhatTest, 1);
AUPRC     = auprc_from_scores(best.yte_bin, sTest);

%% 9) DISPLAY RESULTS

disp(["Best percentile (positive): p", num2str(best.percentile)]);
disp(["Best feature set: ", best.featureSet]);
disp(["Best MFs per input: ", num2str(best.mf)]);
disp(["Best validation AUPRC: ", num2str(best.auprcVal)]);
disp(["Best threshold (val) by F0.5: ", num2str(bestTh)]);
disp(["Val F0.5: ", num2str(bestFb)]);

disp(["Accuracy:  ", num2str(accuracy)]);
disp(["Precision: ", num2str(precision)]);
disp(["Recall:    ", num2str(recall)]);
disp(["F1-score:  ", num2str(F1)]);
disp(["AUPRC:     ", num2str(AUPRC)]);

%% 10) PLOTS
[Rte, Pte] = prcurve_safe(best.yte_bin, sTest);
figure;
plot(Rte, Pte, "LineWidth", 1.5);
grid on;
xlabel("Recall"); ylabel("Precision");
title("ANFIS — Precision–Recall Curve");

figure;
plot(best.trErr, "LineWidth", 1.5); hold on;
if ~isempty(best.chkErr)
    plot(best.chkErr, "LineWidth", 1.5);
    legend("Train error","Validation error","Location","northeast");
else
    legend("Train error","Location","northeast");
end
grid on;
xlabel("Epoch"); ylabel("Error");
title("ANFIS — Training vs Validation Error");

function p = precision_binary(y, yhat)
TP = sum((y==1) & (yhat==1));
FP = sum((y==0) & (yhat==1));
p = TP / max(TP+FP, 1);
end

function r = recall_binary(y, yhat)
TP = sum((y==1) & (yhat==1));
FN = sum((y==1) & (yhat==0));
r = TP / max(TP+FN, 1);
end

function f = fbeta_binary(y, yhat, beta)
p = precision_binary(y, yhat);
r = recall_binary(y, yhat);
b2 = beta^2;
den = b2*p + r;
if den == 0
    f = 0;
else
    f = (1+b2)*p*r/den;
end
end

function au = auprc_from_scores(y, s)
[R, P] = prcurve_safe(y, s);
if isempty(R) || isempty(P)
    au = NaN;
else
    au = trapz(R, P);
end
end

function [R, P] = prcurve_safe(y, s)
y = double(y(:));
s = double(s(:));

if max(s) - min(s) < 1e-12
    R = []; P = [];
    return;
end

[R, P] = perfcurve(y, s, 1, "xCrit","reca","yCrit","prec");

mask = ~(isnan(R) | isnan(P));
R = R(mask);
P = P(mask);

[RR, idx] = sort(R);
PP = P(idx);

R = RR;
P = PP;
end
