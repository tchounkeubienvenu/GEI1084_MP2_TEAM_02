% mp2_system_validation.m
% GEI1084, mini-projet 2, equipe 02 : validation au niveau du systeme (tache SYS.1).
%
% Sur la meme realisation figee (meme canal, memes symboles, meme bruit), le script compare :
%   le ZF exact (MATLAB), le NSE2 calcule par MATLAB, et le NSE2 dont la matrice A^-1_(2)
%   a ete calculee par CUDA (V1, V2 et V3).
% Critere : pour chaque version CUDA, meme nombre de bits faux que le NSE2 MATLAB (codages binaire
% et Gray) et ecart d'EVM RMS d'au plus 0,01 point de pourcentage.
% A lancer dans MATLAB apres mp2_reference et apres le script preuves :  mp2_system_validation

clc; clear; close all;

racine = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dossierData = fullfile(racine, '03_Validation', 'MATLAB_Comparison', 'data');
dossierSys = fullfile(racine, '03_Validation', 'System_Level');
load(fullfile(dossierData, 'realisation.mat'));
[jeton2, SEED2] = mp2_lire_identite(fullfile(racine, '05_Reproducibility', 'MP2_identity.txt'));
if SEED2 ~= SEED
    error('La realisation enregistree (SEED=%d) ne correspond pas a MP2_identity.txt (SEED=%d). Relancer mp2_reference.', SEED, SEED2);
end
fprintf('MP2_TOKEN=%s, SEED=%d\n', jeton, SEED);

noms = {'ZF exact (MATLAB)', 'NSE2 (MATLAB)', 'NSE2 CUDA V1', 'NSE2 CUDA V2', 'NSE2 CUDA V3'};
cles = {'zf_exact', 'nse2_matlab', 'nse2_cuda_v1', 'nse2_cuda_v2', 'nse2_cuda_v3'};
W = {Ainv, Ainv2, ...
     mp2_lire_bin_single(fullfile(dossierData, 'Ainv2_v1.bin'), K), ...
     mp2_lire_bin_single(fullfile(dossierData, 'Ainv2_v2.bin'), K), ...
     mp2_lire_bin_single(fullfile(dossierData, 'Ainv2_v3.bin'), K)};

nd = numel(noms);
res = zeros(nd, 6);   % erreurs binaire, BER binaire, erreurs Gray, BER Gray, EVM RMS, EVM max
for d = 1:nd
    [e, b, eg, bg, rmsEVM, maxEVM, x] = mp2_metriques(W{d}, H, receivedSignalK, receivedSignalGK, dataIn, dataMod, M, k);
    res(d, :) = [e, b, eg, bg, rmsEVM, maxEVM];
    % Constellation : symboles detectes en vert, positions ideales en noir (comme le script fourni)
    fig = scatterplot(x, 1, 0, 'g.');
    hold on
    scatterplot(dataMod, 1, 0, 'k*', fig);
    title(sprintf('%s : EVM RMS %.2f %%', noms{d}, rmsEVM));
    saveas(fig, fullfile(dossierSys, ['constellation_' cles{d} '.png']));
    close(fig);
end

% Fichier de synthese
ref = res(2, :);                                    % NSE2 MATLAB
fid = fopen(fullfile(dossierSys, 'ber_evm_summary.csv'), 'w');
fprintf(fid, 'detector,bit_errors_binary,ber_binary,bit_errors_gray,ber_gray,rms_evm_percent,max_evm_percent,delta_rms_evm_vs_nse2_matlab,status\n');
tout_ok = true;
for d = 1:nd
    delta = res(d, 5) - ref(5);
    if d <= 2
        st = 'REFERENCE';
    elseif res(d, 1) == ref(1) && res(d, 3) == ref(3) && abs(delta) <= 0.01
        st = 'PASS';
    else
        st = 'FAIL';
        tout_ok = false;
    end
    fprintf(fid, '%s,%d,%.6e,%d,%.6e,%.6f,%.6f,%.3e,%s\n', cles{d}, res(d,1), res(d,2), res(d,3), res(d,4), res(d,5), res(d,6), delta, st);
end
fclose(fid);

fid = fopen(fullfile(dossierSys, 'system_validation_summary.txt'), 'w');
fprintf(fid, 'GEI1084 mini-projet 2, equipe 02 : validation au niveau du systeme (SYS.1)\n');
fprintf(fid, 'MP2_TOKEN = %s\nSEED = %d\n', jeton, SEED);
fprintf(fid, 'Meme realisation pour tous les detecteurs : canal H %d x %d, %d bits, SNR %d dB par bit\n', N, K, numel(dataIn), SNR);
fprintf(fid, 'Critere : meme nombre de bits faux que le NSE2 MATLAB (binaire et Gray), ecart d''EVM RMS <= 0,01 point\n\n');
for d = 1:nd
    fprintf(fid, '%-18s : %d erreurs (binaire), %d erreurs (Gray), EVM RMS %.4f %%, EVM max %.4f %%\n', ...
            noms{d}, res(d,1), res(d,3), res(d,5), res(d,6));
end
fprintf(fid, '\nEcart d''EVM RMS du NSE2 par rapport au ZF exact : %.4f point(s)\n', res(2,5) - res(1,5));
if tout_ok
    fprintf(fid, 'Resultat : PASS, les trois versions CUDA donnent le meme detecteur que le NSE2 MATLAB\n');
else
    fprintf(fid, 'Resultat : FAIL, au moins une version CUDA s''ecarte du NSE2 MATLAB\n');
end
fclose(fid);

type(fullfile(dossierSys, 'system_validation_summary.txt'));
fprintf('mp2_system_validation : termine\n');
