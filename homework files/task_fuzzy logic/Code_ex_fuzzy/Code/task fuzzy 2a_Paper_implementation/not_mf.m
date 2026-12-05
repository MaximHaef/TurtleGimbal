function y = not_mf(x, p)   % p = [a c w]
m = 1 ./ (1 + exp(-p(1)*(x-p(2))));
y = (1 - m.^p(3)).^(1/p(3));
end