'use strict';
const $ = (id) => document.getElementById(id);
const strings = {
  new: ['New chat', 'Nouveau chat'],
  title: ['What should we try?', 'On teste quoi ?'],
  intro: [
    'Send a prompt and watch the engine work on your machine.',
    'Envoie un message et suis les performances du moteur sur ta machine.',
  ],
  limit: ['Output limit', 'Limite de sortie'],
  private: ['Local inference · No telemetry', 'Inférence locale · Sans télémétrie'],
  hint: ['Shift + Enter for a new line', 'Maj + Entrée pour revenir à la ligne'],
  perf: ['Performance', 'Performances'],
  first: ['Time to first token', 'Premier token'],
  time: ['Total time', 'Durée totale'],
  accept: ['Drafts accepted', 'Tokens proposés retenus'],
  rate: ['Average speed by token', 'Débit moyen par token'],
  context: ['Context window', 'Fenêtre de contexte'],
  ram: ['Reused from RAM', 'Réutilisés en RAM'],
  ssd: ['Reused from disk', 'Réutilisés sur disque'],
  engine: ['Engine', 'Moteur'],
  backend: ['Backend', 'Calcul'],
  weights: ['Weights', 'Poids'],
  draft: ['Draft source', 'Brouillon'],
  prompt: ['Message the local model…', 'Écris au modèle local…'],
  send: ['Send', 'Envoyer'],
  stop: ['Stop', 'Arrêter'],
  copy: ['Copy', 'Copier'],
  you: ['You', 'Toi'],
  local: ['Local', 'Local'],
  running: ['Generating', 'Génération'],
  offline: ['Unavailable', 'Indisponible'],
  failed: [
    'Connection lost. Check the server and try again.',
    'Connexion perdue. Vérifie le serveur et réessaie.',
  ],
  lookup: ['Prompt lookup', 'Contexte'],
  off: ['Off', 'Désactivé'],
  model: ['Model', 'Modèle'],
  stopped: ['Stopped', 'Arrêté'],
  capped: ['Output limit reached', 'Limite de sortie atteinte'],
  empty: ['Empty reply. Try another prompt.', 'Réponse vide. Essaie une autre question.'],
  busy: [
    'A generation is in progress. Try again shortly.',
    'Une génération est en cours. Réessaie dans un instant.',
  ],
  long: [
    'Shorten the prompt or reduce the output limit.',
    'Raccourcis le message ou réduis la limite de sortie.',
  ],
};
const seeds = [
  ['bolt', 'Explain how a rainbow forms.', 'Explique la formation d’un arc-en-ciel.'],
  [
    'code',
    'Write a Python function to sort a list.',
    'Écris une fonction Python pour trier une liste.',
  ],
  [
    'layers',
    'What is the difference between RAM and an SSD?',
    'Quelle différence entre la RAM et un SSD ?',
  ],
];
let fr = navigator.language.startsWith('fr'),
  info = null,
  controller = null,
  historyItems = [],
  last = null,
  samples = [];
const t = (k) => strings[k][Number(fr)];
const number = (n, d = 0) => n.toLocaleString(fr ? 'fr-FR' : 'en-US', { maximumFractionDigits: d });
function icon(id) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS(svg.namespaceURI, 'use');
  use.setAttribute('href', '#' + id);
  svg.append(use);
  return svg;
}
function status() {
  $('status').className = controller ? 'running' : info ? 'ready' : '';
  $('status').textContent = controller ? t('running') : info ? t('local') : t('offline');
  $('send').disabled = !controller && (!info || !$('input').value.trim());
  $('send').setAttribute('aria-label', controller ? t('stop') : t('send'));
  $('send').type = controller ? 'button' : 'submit';
  $('send').replaceChildren(icon(controller ? 'stop' : 'arrow'));
  $('new').disabled = !!controller;
  $('new').setAttribute('aria-label', t('new'));
}
function language() {
  document.documentElement.lang = fr ? 'fr' : 'en';
  $('lang').textContent = fr ? 'EN' : 'FR';
  $('lang').title = fr ? 'English' : 'Français';
  document.querySelectorAll('[data-i]').forEach((n) => (n.textContent = t(n.dataset.i)));
  $('input').placeholder = t('prompt');
  $('input').setAttribute('aria-label', t('prompt'));
  $('prompts').replaceChildren();
  for (const [id, en, text] of seeds) {
    const button = document.createElement('button');
    button.append(icon(id), document.createTextNode(fr ? text : en), icon('reply'));
    button.onclick = () => {
      $('input').value = fr ? text : en;
      status();
      $('input').focus();
    };
    $('prompts').append(button);
  }
  document.querySelectorAll('.user .author span').forEach((n) => (n.textContent = t('you')));
  document
    .querySelectorAll('.author button')
    .forEach((n) => n.setAttribute('aria-label', t('copy')));
  document
    .querySelectorAll('.finish')
    .forEach((node) => (node.textContent = t('capped') + ' · ' + node.dataset.count + ' tokens'));
  status();
  metrics(last);
}
function metrics(s) {
  if (!info) return;
  $('model').textContent = info.model;
  $('backend').textContent = info.backend === 'metal' ? 'Metal' : info.backend.toUpperCase();
  const formats = [info.q4 ? 'Q4' : '', info.q8 ? 'Q8' : ''].filter(Boolean).join(' + ');
  $('weights').textContent = formats + ' · ' + number(info.matrix_bytes / 1048576) + ' MiB';
  $('draft').textContent = t(!info.speculate ? 'off' : info.draft ? 'model' : 'lookup');
  const count = s?.completion_tokens || 0,
    used = (s?.prompt_tokens || 0) + count;
  $('rate').textContent = count > 1 ? number(s.decode_tps, 1) : '—';
  $('count').textContent = number(count) + ' tokens';
  $('mobileRate').textContent =
    count > 1 ? number(s.decode_tps, 1) + ' tok/s · ' + number(s.ttft_ms, 1) + ' ms' : '—';
  $('ttft').textContent = s ? number(s.ttft_ms, 1) + ' ms' : '—';
  $('time').textContent = s ? number(s.total_ms / 1000, 3) + ' s' : '—';
  $('accept').textContent = s?.proposed ? s.accepted + ' / ' + s.proposed : '—';
  $('ram').textContent = s ? number(s.cache.ram) + ' tokens' : '—';
  $('ssd').textContent = s ? number(s.cache.disk) + ' tokens' : '—';
  $('usage').textContent = number(used) + ' / ' + number(info.context) + ' tokens';
  const pct = (used / info.context) * 100;
  $('pct').textContent = number(pct, 1) + '%';
  $('used').style.width = pct + '%';
  const max = Math.max(1, ...samples);
  const pts = samples.map((v, i) =>
    [(300 * i) / Math.max(1, samples.length - 1), 81 - (72 * v) / max].join(','),
  );
  const line = pts.length > 1 ? 'M' + pts.join('L') : '';
  $('trace').setAttribute('d', line);
  $('area').setAttribute('d', line ? line + 'L300 82L0 82Z' : '');
  $('chart').setAttribute('aria-label', t('rate') + ' · ' + $('rate').textContent + ' tokens/s');
}
function message(role, content) {
  const node = $('message').content.firstElementChild.cloneNode(true);
  node.className = role;
  node.querySelector('.author span').textContent = role === 'user' ? t('you') : 'Silex';
  const copy = node.querySelector('button'),
    body = node.querySelector('.text');
  copy.setAttribute('aria-label', t('copy'));
  body.textContent = content;
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(body.dataset.source ?? body.textContent);
      copy.replaceChildren(icon('check'));
      setTimeout(() => copy.replaceChildren(icon('copy')), 1200);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(body);
      getSelection().removeAllRanges();
      getSelection().addRange(range);
    }
  };
  $('thread').append(node);
  return body;
}
// Only text nodes and a small set of formatting elements. Generated HTML is inert.
function format(body, content) {
  body.replaceChildren();
  body.dataset.source = content;
  const tick = String.fromCharCode(96);
  for (const [i, block] of content.split(tick.repeat(3)).entries()) {
    if (i % 2) {
      const el = document.createElement('pre');
      el.textContent = block.replace(/^[a-z0-9+-]*\n/i, '').trimEnd();
      body.append(el);
      continue;
    }
    for (const [j, part] of block.split(tick).entries()) {
      if (j % 2) {
        const el = document.createElement('code');
        el.textContent = part;
        body.append(el);
        continue;
      }
      part.split('**').forEach((piece, k) => {
        if (k % 2) {
          const el = document.createElement('strong');
          el.textContent = piece;
          body.append(el);
        } else body.append(piece);
      });
    }
  }
}
function resize() {
  const box = $('input');
  box.style.height = 'auto';
  box.style.height = Math.min(150, box.scrollHeight) + 'px';
}
async function submit(ev) {
  ev.preventDefault();
  const input = $('input'),
    prompt = input.value.trim();
  if (controller || !info || !prompt) return;
  const messages = [...historyItems, { role: 'user', content: prompt }];
  controller = new AbortController();
  $('problem').textContent = '';
  $('welcome').hidden = true;
  input.value = '';
  resize();
  status();
  samples = [];
  last = null;
  metrics(null);
  const user = message('user', prompt),
    body = message('assistant', '…'),
    scroller = $('scroll');
  scroller.scrollTop = scroller.scrollHeight;
  let answer = '',
    frame = null,
    done = false;
  const paint = () => {
    frame = null;
    const stick = scroller.scrollHeight - scroller.clientHeight - scroller.scrollTop < 90;
    body.textContent = answer;
    metrics(last);
    if (stick) scroller.scrollTop = scroller.scrollHeight;
  };
  try {
    const response = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        model: info.model,
        messages,
        stream: true,
        silex_metrics: true,
        max_tokens: Number($('limit').value),
      }),
    });
    if (!response.ok) {
      const error = (await response.json().catch(() => ({}))).error?.message;
      throw new Error(
        response.status === 429
          ? t('busy')
          : error?.includes('context limit')
            ? t('long')
            : error || t('failed'),
      );
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '';
    while (!done) {
      const part = await reader.read();
      if (part.done) break;
      buffer += part.value;
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const data = line.slice(5).trim();
        if (data === '[DONE]') {
          done = true;
          break;
        }
        const item = JSON.parse(data);
        if (item.error) throw new Error(item.error.message);
        answer += item.choices[0].delta.content || '';
        if (item.silex) {
          last = item.silex;
          if (last.completion_tokens > 1 && !item.choices[0].finish_reason)
            samples.push(last.decode_tps);
        }
        if (!frame) frame = requestAnimationFrame(paint);
      }
    }
    if (!done) throw new Error(t('failed'));
    if (!answer) throw new Error(t('empty'));
  } catch (e) {
    $('problem').textContent = e.name === 'AbortError' ? t('stopped') : e.message || t('failed');
  } finally {
    if (frame) cancelAnimationFrame(frame);
    paint();
    if (answer) {
      const stick = scroller.scrollHeight - scroller.clientHeight - scroller.scrollTop < 90;
      format(body, answer);
      if (done && last?.finish_reason === 'length') {
        const note = document.createElement('p');
        note.className = 'finish';
        note.dataset.count = last.completion_tokens;
        note.textContent = t('capped') + ' · ' + last.completion_tokens + ' tokens';
        body.after(note);
      }
      if (stick) scroller.scrollTop = scroller.scrollHeight;
      historyItems = [...messages, { role: 'assistant', content: answer }];
    } else {
      user.closest('article').remove();
      body.closest('article').remove();
      input.value = prompt;
      resize();
      $('welcome').hidden = !!historyItems.length;
    }
    controller = null;
    status();
    if (innerWidth > 860) input.focus();
  }
}
$('lang').onclick = () => {
  fr = !fr;
  language();
};
$('drawer').onclick = () => {
  $('drawer').setAttribute('aria-expanded', String($('details').classList.toggle('open')));
};
$('input').oninput = () => {
  status();
  resize();
};
$('input').onkeydown = (ev) => {
  if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing) {
    ev.preventDefault();
    if (!controller) document.querySelector('form').requestSubmit();
  }
};
$('send').onclick = (e) => {
  if (controller) {
    e.preventDefault();
    controller.abort();
  }
};
document.querySelector('form').onsubmit = submit;
$('new').onclick = () => {
  historyItems = [];
  last = null;
  samples = [];
  $('thread').replaceChildren();
  $('welcome').hidden = false;
  $('input').value = '';
  $('problem').textContent = '';
  metrics(null);
  resize();
  status();
  $('input').focus();
};
language();
fetch('/health')
  .then((r) => r.json())
  .then((data) => {
    info = data;
    language();
  })
  .catch(() => {
    $('problem').textContent = t('failed');
  });
