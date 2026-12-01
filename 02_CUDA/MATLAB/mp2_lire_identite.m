function [jeton, graine] = mp2_lire_identite(fichier)
% MP2_LIRE_IDENTITE  Lit MP2_TOKEN et SEED dans 05_Reproducibility/MP2_identity.txt.
% Ce fichier est ecrit par build\mp2_identity.exe (regle du laboratoire 5).
% GEI1084, mini-projet 2, equipe 02.

texte = fileread(fichier);
t = regexp(texte, 'MP2_TOKEN\s*=\s*(\S+)', 'tokens', 'once');
s = regexp(texte, 'SEED\s*=\s*(\d+)', 'tokens', 'once');
if isempty(t) || isempty(s)
    error('MP2_identity.txt ne contient pas MP2_TOKEN et SEED. Lancer d''abord identite dans l''invite de commandes.');
end
jeton = t{1};
graine = str2double(s{1});
end
