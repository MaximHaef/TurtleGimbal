function y = yagerOr(x)
w = 2;
y = min(1, sum(x.^w, 1).^(1/w));
end