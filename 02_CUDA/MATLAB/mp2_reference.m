% mp2_reference.m
% GEI1084, mini-projet 2, equipe 02 : realisation MATLAB figee et matrices de reference pour CUDA.
%
% Ce script reprend la simulation du script fourni par l'enseignant (uplink_massive_MIMO_detection.m :
% memes parametres, memes appels, meme ordre de tirage). Changements de l'equipe, marques "MP2" :
%   1. la graine SEED de l'equipe remplace "rng default" ;
%   2. la chaine NSE2 est calculee dans l'ordre de la V1 (D^-1, T1, T2, A^-1_(2)) ;
%   3. le detecteur NSE2 est ajoute a cote du ZF exact ;
%   4. les matrices sont ecrites en double, rangees par lignes, pour les programmes CUDA ;
%   5. un lot de B = 64 matrices A(r) independantes est tire pour la V4.
% A lancer dans MATLAB, depuis n'importe quel dossier :  mp2_reference

clc; clear; close all;

% Dossiers : ce fichier est dans GEI1084_MP2_TEAM_02\02_CUDA\MATLAB
racine = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dossierData = fullfile(racine, '03_Validation', 'MATLAB_Comparison', 'data');
dossierSys = fullfile(racine, '03_Validation', 'System_Level');
if ~exist(dossierData, 'dir'), mkdir(dossierData); end
if ~exist(dossierSys, 'dir'), mkdir(dossierSys); end

% MP2 (1) : identite de l'equipe (ecrite par build\mp2_identity.exe)
[jeton, SEED] = mp2_lire_identite(fullfile(racine, '05_Reproducibility', 'MP2_identity.txt'));
fprintf('MP2_TOKEN=%s, SEED=%d\n', jeton, SEED);

% Parametres du script fourni
M = 4;              % ordre de modulation (4-QAM)
K = 32;             % nombre d'utilisateurs
N = 256;            % nombre d'antennes de la station de base
k = log2(M);        % bits par symbole
n = 3000*k*K;       % nombre de bits
SNR = 15;

rng(SEED, 'twister');                         % MP2 (1) : a la place de "rng default"

% Simulation : memes lignes que le script fourni
dataIn = randi([0 1], n, 1);
dataInMatrix = reshape(dataIn, length(dataIn)/k, k);
dataSymbolsIn = bi2de(dataInMatrix);
dataMod = qammod(dataSymbolsIn, M, 'bin');
dataModG = qammod(dataSymbolsIn, M);
dataModK = reshape(dataMod, K, length(dataMod)/K);
dataModGK = reshape(dataModG, K, length(dataMod)/K);
H = randn(N, K) + 0*1i*randn(N, K);           % canal reel : la partie imaginaire est nulle
receivedSignalK = H*dataModK;
receivedSignalGK = H*dataModGK;
snr = SNR + 10*log10(k);
receivedSignalK = awgn(receivedSignalK, snr, 'measured');
receivedSignalGK = awgn(receivedSignalGK, snr, 'measured');

% MP2 (2) : chaine NSE2 dans l'ordre de la V1
A = H'*H;
D = diag(diag(A));
E = A - D;
Dinv = inv(D);
T1 = Dinv*E;
T2 = T1*Dinv;
Ainv2 = Dinv - T2;
Ainv = inv(A);                                % ZF exact, reference supplementaire
rayon = max(abs(eig(Dinv*E)));                % rayon spectral de D^-1 E (convergence de la serie)

% MP2 (4) : matrices pour CUDA (double, rangees par lignes)
mp2_ecrire_bin(fullfile(dossierData, 'A.bin'), A);
mp2_ecrire_bin(fullfile(dossierData, 'Dinv_ref.bin'), Dinv);
mp2_ecrire_bin(fullfile(dossierData, 'T1_ref.bin'), T1);
mp2_ecrire_bin(fullfile(dossierData, 'T2_ref.bin'), T2);
mp2_ecrire_bin(fullfile(dossierData, 'Ainv2_ref.bin'), Ainv2);
L = reshape(0:K*K-1, K, K).';                 % L(i,j) = (i-1)*K + (j-1) : controle du rangement
mp2_ecrire_bin(fullfile(dossierData, 'layout_check.bin'), L);

% MP2 (5) : lot de la V4, B canaux independants tires a la suite avec la meme graine
B = 64;
Ab = zeros(K, K, B);
Ainv2b = zeros(K, K, B);
for r = 1:B
    Hr = randn(N, K);
    Ar = Hr'*Hr;
    Dr = diag(diag(Ar));
    Drinv = inv(Dr);
    Ab(:, :, r) = Ar;
    Ainv2b(:, :, r) = Drinv - (Drinv*(Ar - Dr))*Drinv;
end
mp2_ecrire_bin(fullfile(dossierData, 'A_batch.bin'), Ab);
mp2_ecrire_bin(fullfile(dossierData, 'Ainv2_batch_ref.bin'), Ainv2b);

% MP2 (3) : detecteurs ZF exact et NSE2, calcules dans MATLAB
[e1, b1, eg1, bg1, rms1, max1] = mp2_metriques(Ainv, H, receivedSignalK, receivedSignalGK, dataIn, dataMod, M, k);
[e2, b2, eg2, bg2, rms2, max2] = mp2_metriques(Ainv2, H, receivedSignalK, receivedSignalGK, dataIn, dataMod, M, k);

% Resume de la reference
fid = fopen(fullfile(dossierSys, 'matlab_reference_summary.txt'), 'w');
fprintf(fid, 'GEI1084 mini-projet 2, equipe 02 : realisation MATLAB figee\n');
fprintf(fid, 'MP2_TOKEN = %s\nSEED = %d\n', jeton, SEED);
fprintf(fid, 'MATLAB %s\n\n', version);
fprintf(fid, 'Dimensions\n');
fprintf(fid, '  H : %d x %d ; A, D, E, D^-1, T1, T2, A^-1_(2) : %d x %d\n', size(H,1), size(H,2), size(A,1), size(A,2));
fprintf(fid, '  bits : %d ; symboles par utilisateur : %d ; signal recu : %d x %d\n', n, size(dataModK,2), size(receivedSignalK,1), size(receivedSignalK,2));
fprintf(fid, '  SNR par bit : %d dB ; SNR par symbole donne a awgn : %.2f dB\n', SNR, snr);
fprintf(fid, '  partie imaginaire maximale de A : %g\n', max(abs(imag(A(:)))));
fprintf(fid, '  rayon spectral de D^-1 E : %.4f\n\n', rayon);
fprintf(fid, 'detecteur ; erreurs binaire ; BER binaire ; erreurs Gray ; BER Gray ; EVM RMS (%%) ; EVM max (%%)\n');
fprintf(fid, 'ZF exact ; %d ; %.3e ; %d ; %.3e ; %.4f ; %.4f\n', e1, b1, eg1, bg1, rms1, max1);
fprintf(fid, 'NSE2 MATLAB ; %d ; %.3e ; %d ; %.3e ; %.4f ; %.4f\n\n', e2, b2, eg2, bg2, rms2, max2);
fprintf(fid, 'Lot V4 : %d matrices A(r) de %d x %d, canaux independants tires apres la realisation principale\n', B, K, K);
fclose(fid);

% Empreinte de la realisation : deux executions doivent donner deux lignes identiques (sauf l'heure)
fid = fopen(fullfile(racine, '05_Reproducibility', 'reproducibility_check.txt'), 'a');
fprintf(fid, 'SEED=%d ; somme(A)=%.15e ; A(1,2)=%.15e ; Ainv2(1,2)=%.15e ; somme(lot)=%.15e ; EVM NSE2=%.6f ; erreurs NSE2=%d | %s\n', ...
        SEED, sum(real(A(:))), real(A(1,2)), real(Ainv2(1,2)), sum(Ab(:)), rms2, e2, datestr(now, 'yyyy-mm-dd HH:MM:SS'));
fclose(fid);

% Donnees de la realisation pour la validation au niveau du systeme (mp2_system_validation)
save(fullfile(dossierData, 'realisation.mat'), 'H', 'dataIn', 'dataMod', 'dataModK', ...
     'receivedSignalK', 'receivedSignalGK', 'A', 'Ainv', 'Ainv2', 'M', 'k', 'K', 'N', 'SNR', 'SEED', 'jeton');

fprintf('Partie imaginaire maximale de A : %g\n', max(abs(imag(A(:)))));
fprintf('Rayon spectral de D^-1 E : %.4f\n', rayon);
fprintf('ZF exact    : %d erreurs (binaire), %d erreurs (Gray), EVM RMS %.4f %%, EVM max %.4f %%\n', e1, eg1, rms1, max1);
fprintf('NSE2 MATLAB : %d erreurs (binaire), %d erreurs (Gray), EVM RMS %.4f %%, EVM max %.4f %%\n', e2, eg2, rms2, max2);
fprintf('Fichiers ecrits dans %s\n', dossierData);
fprintf('mp2_reference : termine\n');
