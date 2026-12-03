function y = hedge_mf(x, p)   % p = [a c power]
y = (1 ./ (1 + exp(-p(1)*(x-p(2))))).^p(3);
end