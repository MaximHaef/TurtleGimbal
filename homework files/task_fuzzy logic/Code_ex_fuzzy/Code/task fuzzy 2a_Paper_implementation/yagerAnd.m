function y = yagerAnd(x)
w = 2;
y = 1 - min(1, sum((1-x).^w, 1).^(1/w));
end