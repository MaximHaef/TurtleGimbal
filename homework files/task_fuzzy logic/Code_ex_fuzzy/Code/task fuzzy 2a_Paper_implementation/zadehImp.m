function y = zadehImp(x1, x2)   % x1 = Feuerstärke, x2 = Output-MF
if nargin == 1               % Einzel-Form [w outputmf]
    x2 = x1(:,2:end);  x1 = repmat(x1(:,1),1,size(x2,2));
end
y = max(min(x1,x2), 1-x1);
y(x1 == 0) = 0;              % siehe Warnung
end