function M = mp2_lire_bin_single(fichier, K)
% MP2_LIRE_BIN_SINGLE  Lit une matrice K x K en float (single) ecrite par CUDA, rangee par lignes.
% Les valeurs du fichier se suivent ligne par ligne ; reshape remplit par colonnes,
% donc la transposee redonne la matrice dans le bon sens.
% GEI1084, mini-projet 2, equipe 02.

fid = fopen(fichier, 'r');
if fid < 0
    error('Fichier introuvable : %s. Lancer d''abord preuves dans l''invite de commandes.', fichier);
end
v = fread(fid, K*K, 'single');
fclose(fid);
if numel(v) ~= K*K
    error('Taille inattendue pour %s', fichier);
end
M = double(reshape(v, K, K).');
end
