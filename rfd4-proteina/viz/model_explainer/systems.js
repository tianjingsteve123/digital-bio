(() => {
  const figure = document.querySelector('#tensor-cost');
  const matrix = figure.querySelector('#matrix');
  const rows = figure.querySelector('#dot-rows');
  const sum = figure.querySelector('#dot-sum');
  const chart = figure.querySelector('#cost-chart');

  // Three columns of each projection, ordered by k = 2, 3, 5.
  // The first output matches the initial values in the separate triangle lab.
  const A = {1: [0.8, -0.3, 0.5], 6: [0.4, 0.6, -0.2], 7: [-0.5, 0.1, 0.3]};
  const B = {4: [0.6, 0.4, -0.6], 8: [-0.2, 0.8, 0.4], 9: [0.5, -0.3, 0.2]};
  const products = (i, j) => A[i].map((value, k) => value * B[j][k]);
  const total = values => values.reduce((a, b) => a + b, 0);
  const decimal = value => value.toFixed(2).replace('-', '−');

  function element(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  }

  function selectOutput(i, j) {
    const terms = products(i, j);
    for (const radio of matrix.querySelectorAll('input')) {
      radio.checked = radio.value === i + ',' + j;
    }
    for (const label of matrix.querySelectorAll('[data-axis]')) {
      const axis = label.dataset.axis;
      label.classList.toggle('selected-axis', axis === 'i' + i || axis === 'j' + j);
    }
    rows.replaceChildren();
    for (const [title, values] of [['A 第 ' + i + ' 行', A[i]], ['B 第 ' + j + ' 行', B[j]], ['逐项乘积', terms]]) {
      const row = rows.insertRow();
      const heading = element('th', title);
      heading.scope = 'row';
      row.append(heading);
      for (const value of values) row.insertCell().textContent = decimal(value);
    }
    const expression = terms.map((value, k) => {
      if (k === 0) return decimal(value);
      return (value < 0 ? ' − ' : ' + ') + decimal(Math.abs(value));
    }).join('');
    sum.replaceChildren(element('span', 'ΔZ[' + i + ', ' + j + ']'), element('span', expression + ' = ' + decimal(total(terms))));
  }

  function axisLabel(axis, index) {
    const label = element('span', axis + ' = ' + index);
    label.dataset.axis = axis + index;
    return label;
  }

  matrix.append(element('span', ''));
  for (const j of Object.keys(B)) matrix.append(axisLabel('j', j));
  for (const i of Object.keys(A)) {
    matrix.append(axisLabel('i', i));
    for (const j of Object.keys(B)) {
      const label = document.createElement('label');
      const radio = document.createElement('input');
      const value = decimal(total(products(i, j)));
      radio.type = 'radio';
      radio.name = 'output-index';
      radio.value = i + ',' + j;
      radio.setAttribute('aria-label', '第 ' + i + ' 行，第 ' + j + ' 列，值为 ' + value);
      radio.addEventListener('change', () => selectOutput(i, j));
      label.append(radio, element('span', value));
      matrix.append(label);
    }
  }

  function drawScale(n) {
    const ratio = n / 1024;
    const pairBytes = n ** 2 * 384 * 2;
    const storage = pairBytes < 2 ** 30 ? pairBytes / 2 ** 20 + ' MiB' : pairBytes / 2 ** 30 + ' GiB';
    const gigaflops = (2 * n ** 3 / 1e9).toFixed(3) + ' GFLOP';
    chart.replaceChildren();
    for (const [label, scale, amount] of [
      ['位置数　N', ratio, n.toLocaleString('en-US') + ' 个'],
      ['关系存储　N² × 384 × 2 B', ratio ** 2, storage],
      ['单通道运算　≈ 2N³', ratio ** 3, gigaflops]
    ]) {
      const row = document.createElement('div');
      const bar = document.createElement('span');
      bar.className = 'cost-bar';
      bar.setAttribute('aria-hidden', 'true');
      for (let k = 0; k < 8; k++) {
        const segment = document.createElement('span');
        if (k < scale) segment.className = 'filled';
        bar.append(segment);
      }
      row.append(element('span', label), bar, element('b', scale + '×'), element('strong', amount));
      chart.append(row);
    }
  }
  const sizes = figure.querySelectorAll('input[name="tensor-length"]');
  for (const size of sizes) size.addEventListener('change', () => drawScale(Number(size.value)));
  selectOutput('1', '4');
  drawScale(Number(figure.querySelector('input[name="tensor-length"]:checked').value));
  figure.hidden = false;
})();
