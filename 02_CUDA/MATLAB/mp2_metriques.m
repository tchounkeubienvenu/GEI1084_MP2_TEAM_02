function [nErr, ber, nErrG, berG, rmsEVM, maxEVM, x] = mp2_metriques(W, H, receivedSignalK, receivedSignalGK, dataIn, dataMod, M, k)
% MP2_METRIQUES  Detection lineaire x = W H' y, puis BER et EVM, avec les memes calculs
% que le script fourni uplink_massive_MIMO_detection.m.
% W est l'inverse exacte de A (ZF) ou une approximation de Neumann d'ordre 2 (NSE2).
% Sorties : erreurs et BER en codage binaire, erreurs et BER en codage de Gray,
% EVM RMS et EVM maximale en %, symboles detectes x (codage binaire).
% GEI1084, mini-projet 2, equipe 02.

xK = W*H'*receivedSignalK;
xGK = W*H'*receivedSignalGK;
x = reshape(xK, length(dataMod), 1);

dataSymbolsOut = qamdemod(x, M, 'bin');
dataSymbolsOutG = qamdemod(reshape(xGK, length(dataMod), 1), M);
dataOutMatrix = de2bi(dataSymbolsOut, k);
dataOut = dataOutMatrix(:);
dataOutMatrixG = de2bi(dataSymbolsOutG, k);
dataOutG = dataOutMatrixG(:);
[nErr, ber] = biterr(dataIn, dataOut);
[nErrG, berG] = biterr(dataIn, dataOutG);

evm = comm.EVM('MaximumEVMOutputPort', true, ...
               'XPercentileEVMOutputPort', true, 'XPercentileValue', 90, ...
               'SymbolCountOutputPort', true);
[rmsEVM, maxEVM, ~, ~] = evm(dataMod, x);
end
