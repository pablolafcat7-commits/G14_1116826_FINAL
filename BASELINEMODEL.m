
clear; clc;

load("split_data_targetB_3class.mat");  

Xtr = X_train_3;
ytr = y_train_3(:);

Xte = X_test_3;
yte = y_test_3(:);

classes = [0 1 2];
K = numel(classes);

%% 1) Train baseline (ECOC + logistic linear)
lambda = 1e-3;

t = templateLinear( ...
    "Learner","logistic", ...
    "Regularization","ridge", ...
    "Lambda", lambda);

M = fitcecoc(Xtr, ytr, ...
    "Learners", t, ...
    "Coding","onevsall");

%% 2) Predict labels and scores on test
[yhat, scores] = predict(M, Xte);
yhat = double(yhat);

%% 3) Basic metrics (one-vs-rest)
accuracy = mean(yhat == yte);

prec = zeros(K,1);
rec  = zeros(K,1);
f1   = zeros(K,1);
auprc = zeros(K,1);

PR_curves = cell(K,1);  % store curves for plotting

for i = 1:K
    c = classes(i);

    y_true = double(yte == c);
    y_pred = double(yhat == c);

    TP = sum((y_true==1) & (y_pred==1));
    FP = sum((y_true==0) & (y_pred==1));
    FN = sum((y_true==1) & (y_pred==0));

    prec(i) = TP / max(TP + FP, 1);
    rec(i)  = TP / max(TP + FN, 1);

    if prec(i) + rec(i) == 0
        f1(i) = 0;
    else
        f1(i) = 2 * prec(i) * rec(i) / (prec(i) + rec(i));
    end

    % Precision-Recall curve (one-vs-rest)
    score_c = scores(:, i);
    [R, P] = perfcurve(y_true, score_c, 1, "xCrit","reca","yCrit","prec");
    PR_curves{i} = struct("R", R, "P", P);

    % AUPRC (area under PR curve)
    auprc(i) = trapz(R, P);
end

precision_macro = mean(prec);
recall_macro    = mean(rec);
f1_macro        = mean(f1);
auprc_macro     = mean(auprc);


disp(["Accuracy: ", num2str(accuracy)]);

disp(["Precision (macro): ", num2str(precision_macro)]);
disp(["Recall (macro):    ", num2str(recall_macro)]);
disp(["F1-score (macro):  ", num2str(f1_macro)]);
disp(["AUPRC (macro OvR): ", num2str(auprc_macro)]);




%% 5) Plot Precision–Recall curves (one-vs-rest)
figure;
hold on; grid on;

for i = 1:K
    R = PR_curves{i}.R;
    P = PR_curves{i}.P;
    plot(R, P, "LineWidth", 1.5);
end

xlabel("Recall");
ylabel("Precision");
title("Precision–Recall Curves (One-vs-Rest) — Baseline Target B (3-class)");
legend("Class 0 (Low)", "Class 1 (Mid)", "Class 2 (High)", "Location", "southwest");

hold off;
