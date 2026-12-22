// The page is complete without this script. It adds the timed race and small controls.
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const race = document.querySelector('.race');
const times = JSON.parse(race.dataset.race);
const lanes = [...race.querySelectorAll('.lane')].map((lane) => ({
  name: lane.querySelector('.who').textContent,
  slab: lane.querySelector('.slab'),
  time: lane.querySelector('.time'),
}));
const choices = [...race.querySelectorAll('[data-tokens]')];
const format = new Intl.NumberFormat(document.documentElement.lang, { maximumFractionDigits: 0 });
let frame = 0;

function draw(elapsed) {
  const measured = times[choices.find((b) => b.ariaPressed === 'true').dataset.tokens];
  const longest = Math.max(...Object.values(measured));
  for (const { name, slab, time } of lanes) {
    const now = Math.min(elapsed, measured[name]);
    slab.style.setProperty('--share', now / longest);
    time.textContent = `${format.format(now)} ms`;
  }
  return elapsed < longest;
}

function play() {
  cancelAnimationFrame(frame);
  if (calm.matches) return draw(Infinity);
  let start;
  const tick = (now) => {
    start ??= now;
    if (draw(now - start)) frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);
}

race.querySelector('.replay').addEventListener('click', play);
for (const button of choices) {
  button.addEventListener('click', () => {
    for (const b of choices) b.ariaPressed = String(b === button);
    play();
  });
}
new IntersectionObserver((entries, observer) => {
  if (!entries.some((e) => e.isIntersecting)) return;
  observer.disconnect();
  play();
}, { threshold: 0.4 }).observe(race.querySelector('.lanes'));

for (const button of document.querySelectorAll('.copy')) {
  const label = button.textContent;
  button.addEventListener('click', async () => {
    await navigator.clipboard.writeText(document.getElementById(button.dataset.copy).textContent);
    button.textContent = button.dataset.done;
    setTimeout(() => (button.textContent = label), 1500);
  });
}

for (const button of document.querySelectorAll('.play')) {
  const image = button.parentElement.querySelector('img');
  const still = image.getAttribute('src');
  const label = button.textContent;
  button.addEventListener('click', () => {
    const playing = image.getAttribute('src') !== still;
    image.src = playing ? still : image.dataset.motion;
    button.textContent = playing ? label : button.dataset.stop;
  });
}
