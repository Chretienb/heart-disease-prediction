// Runs the exported model in the browser: same preprocessing and forward pass as Python.
(function (root) {
  function featurize(v, prep) {
    const x = [];
    prep.numeric.cols.forEach((c, i) => x.push((v[c] - prep.numeric.mean[i]) / prep.numeric.scale[i]));
    prep.nominal.cols.forEach((c, i) => {
      const val = v[c] == null ? prep.nominal.fill[i] : v[c];
      prep.nominal.categories[i].forEach((cat) => x.push(val === cat ? 1 : 0));
    });
    prep.ordinal.cols.forEach((c, i) => {
      const val = v[c] == null ? prep.ordinal.fill[i] : v[c];
      x.push((val - prep.ordinal.mean[i]) / prep.ordinal.scale[i]);
    });
    prep.binary.cols.forEach((c) => x.push(v[c]));
    return x;
  }
  function predictNN(v, M) {
    let a = featurize(v, M.prep);
    const L = M.nn.W.length;
    for (let l = 0; l < L; l++) {
      const W = M.nn.W[l], b = M.nn.b[l];
      const z = b.map((bj, j) => a.reduce((s, ai, i) => s + ai * W[i][j], bj));
      a = l === L - 1 ? z.map((t) => 1 / (1 + Math.exp(-t))) : z.map((t) => Math.max(0, t));
    }
    return a[0];
  }
  function predictLR(v, M) {
    const x = featurize(v, M.prep);
    const z = x.reduce((s, xi, i) => s + xi * M.logreg.coef[i], M.logreg.intercept);
    return 1 / (1 + Math.exp(-z));
  }
  const api = { featurize, predictNN, predictLR };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Predict = api;
})(this);
