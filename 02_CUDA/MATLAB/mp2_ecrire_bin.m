function mp2_ecrire_bin(fichier, M)
% MP2_ECRIRE_BIN  Ecrit une matrice K x K (ou un lot K x K x B) en double, rangee par lignes.
% MATLAB range les matrices par colonnes et le C par lignes : on ecrit la transposee M.'
% pour que le C lise l'element (i, j) a l'indice i*K + j. Pour un lot, les matrices se suivent.
% GEI1084, mini-projet 2, equipe 02.

fid = fopen(fichier, 'w');
if fid < 0
    error('Impossible d''ecrire %s', fichier);
end
for r = 1:size(M, 3)
    fwrite(fid, real(M(:, :, r)).', 'double');
end
fclose(fid);
end
