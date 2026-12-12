/* The two ribbons fade before reaching the title. Draw in CSS pixels. */
function createWave(canvas) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return () => {};

  let width, height, phase = 0;
  const stars = Array.from({ length: 135 }, (_, i) => [
    (i * .61803) % 1, (i * .41421) % 1, .4 + (i % 5) * .18
  ]);

  function ribbon(right) {
    const length = width * .46;
    const gradient = ctx.createLinearGradient(0, 0, length, 0);
    gradient.addColorStop(0, right ? '#53f5ff' : '#79a4ff');
    gradient.addColorStop(.35, right ? '#3bdad9' : '#8893ff');
    gradient.addColorStop(.65, right ? '#5298fa45' : '#5b8fff55');
    gradient.addColorStop(1, '#689bff00');

    ctx.save();
    if (right) {
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
    }
    const path = new Path2D();
    const sweep = Math.sin(phase + (right ? 3 : 0));
    const twist = Math.cos(phase * .86);
    // Vary the curve of each strand to open and close the folds.
    for (let i = 0; i < 40; i++) {
      const d = i / 39;
      const start = (right ? .33 : .54) + .32 * (d - .5) + .06 * sweep;
      path.moveTo(-.02, start);
      path.bezierCurveTo(.28, (right ? .03 : .88) + .3 * d,
        .31, (right ? 1.07 : -.09) - .38 * d + .1 * twist, .72, .55 + .12 * (d - .5) + .045 * sweep);
      path.quadraticCurveTo(.94, .7 - .36 * d, 1, .5);
    }
    const pixels = new Path2D();
    pixels.addPath(path, { a: length, d: height });
    ctx.strokeStyle = gradient;
    ctx.lineWidth = .6;
    ctx.globalAlpha = .13;
    ctx.stroke(pixels);
    ctx.globalAlpha = .76;
    ctx.lineCap = 'round';
    ctx.lineWidth = 1.4;
    ctx.setLineDash([.1, 5.7]);
    ctx.lineDashOffset = -phase * 16;
    ctx.stroke(pixels);
    ctx.restore();
  }

  function paint() {
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = '#bce8ff';
    stars.forEach(([x, y, r], i) => {
      ctx.globalAlpha = (.32 + .21 * Math.sin(i + phase * 2)) * Math.abs(2 * x - 1);
      ctx.beginPath();
      ctx.arc(width * x, height * y, r, 0, Math.PI * 2);
      ctx.fill();
    });
    ribbon(false);
    ribbon(true);
  }

  new ResizeObserver(() => {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    const density = Math.min(devicePixelRatio, 2);
    canvas.width = width * density;
    canvas.height = height * density;
    ctx.scale(density, density);
    paint();
  }).observe(canvas);

  return (elapsed) => {
    phase += elapsed * .00045;
    if (width && height) paint();
  };
}

function setupTimeline() {
  const hero = document.querySelector('.paper-hero');
  const timeline = hero.querySelector('.timeline');
  const strip = timeline.querySelector('.filmstrip');
  const frames = [...strip.querySelectorAll('.frame')];
  const readout = timeline.querySelector('.time-readout');
  const playback = timeline.querySelector('.playback');
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const draw = createWave(hero.querySelector('canvas'));
  const count = frames.length;
  let current = frames.findIndex(frame => frame.matches('[aria-pressed="true"]'));
  let playing = !motion.matches;
  let visible = false;
  let interval, animation, lastPaint;

  function select(index) {
    current = (index + count) % count;
    frames.forEach((frame, i) => {
      // Wrap only at the masked edges, never slide across the center.
      const half = Math.floor(count / 2);
      const offset = (i - current + count + half) % count - half;
      const previous = Number(frame.style.getPropertyValue('--offset'));
      if (Math.abs(offset - previous) > count / 2) {
        frame.classList.add('wrapping');
        frame.style.setProperty('--offset', previous - Math.sign(previous) * count);
        frame.getBoundingClientRect();
        frame.classList.remove('wrapping');
      }
      frame.style.setProperty('--offset', offset);
      frame.setAttribute('aria-pressed', String(i === current));
      frame.tabIndex = i === current ? 0 : -1;
    });
    readout.replaceChildren(frames[current].querySelector('span').cloneNode(true));
  }

  function animate(now) {
    // Keep the ambient motion slow, even on high-refresh displays.
    if (now - lastPaint >= 40) {
      draw(Math.min(now - lastPaint, 80));
      lastPaint = now;
    }
    animation = requestAnimationFrame(animate);
  }

  function updatePlayback() {
    clearInterval(interval);
    cancelAnimationFrame(animation);
    timeline.classList.toggle('paused', !playing);
    playback.setAttribute('aria-label', playing ? 'Pause animation' : 'Play animation');
    readout.setAttribute('aria-live', playing ? 'off' : 'polite');
    if (!playing || !visible || document.hidden) return;
    interval = setInterval(() => select(current + 1), 5000);
    if (!motion.matches) {
      lastPaint = performance.now();
      animation = requestAnimationFrame(animate);
    }
  }

  function manualSelect(index) {
    playing = false;
    updatePlayback();
    select(index);
  }

  playback.addEventListener('click', () => {
    playing = !playing;
    updatePlayback();
  });
  timeline.querySelector('.previous').addEventListener('click', () => manualSelect(current - 1));
  timeline.querySelector('.next').addEventListener('click', () => manualSelect(current + 1));
  frames.forEach((frame, i) => frame.addEventListener('click', () => manualSelect(i)));

  strip.addEventListener('focusin', event => {
    if (event.target.matches(':focus-visible')) {
      playing = false;
      updatePlayback();
    }
  });
  timeline.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    manualSelect(current + (event.key === 'ArrowLeft' ? -1 : 1));
    if (strip.contains(event.target)) frames[current].focus({ preventScroll: true });
  });

  let startX;
  strip.addEventListener('pointerdown', event => {
    if (event.isPrimary) startX = event.clientX;
  });
  strip.addEventListener('pointercancel', () => { startX = null; });
  strip.addEventListener('pointerup', event => {
    if (!event.isPrimary || startX == null) return;
    const delta = event.clientX - startX;
    startX = null;
    if (Math.abs(delta) < 40) return;
    manualSelect(current + (delta < 0 ? 1 : -1));
    // Swiping inside a single frame can also synthesize a click.
    const cancelClick = event => event.stopPropagation();
    strip.addEventListener('click', cancelClick, { capture: true, once: true });
    setTimeout(() => strip.removeEventListener('click', cancelClick, true), 300);
  });

  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    updatePlayback();
  }).observe(hero);
  document.addEventListener('visibilitychange', updatePlayback);
  motion.addEventListener('change', () => {
    playing = !motion.matches;
    updatePlayback();
  });
  select(current);
  updatePlayback();
  timeline.querySelector('.timeline-controls').hidden = false;
}

function setupNavigation() {
  const nav = document.querySelector('.site-nav');
  const toggle = nav.querySelector('.nav-toggle');
  const progress = nav.querySelector('.scroll-progress');
  const links = [...nav.querySelectorAll('.nav-link')];
  const sections = links.map(link => document.querySelector(link.hash));

  function closeMenu() {
    toggle.setAttribute('aria-expanded', 'false');
  }

  toggle.hidden = false;
  toggle.addEventListener('click', () => {
    toggle.setAttribute('aria-expanded', String(toggle.getAttribute('aria-expanded') !== 'true'));
  });
  document.addEventListener('click', event => {
    if (!toggle.contains(event.target)) closeMenu();
  });
  document.addEventListener('focusin', event => {
    if (!nav.contains(event.target)) closeMenu();
  });
  nav.addEventListener('keydown', event => {
    if (event.key === 'Escape' && toggle.getAttribute('aria-expanded') === 'true') {
      closeMenu();
      toggle.focus();
    }
  });

  let current = -1;
  function updatePosition() {
    const progressRatio = window.scrollY / (document.documentElement.scrollHeight - innerHeight || 1);
    const threshold = nav.offsetHeight + 75;
    let active = sections.length - 1;
    if (progressRatio < .999) {
      while (active >= 0 && sections[active].getBoundingClientRect().top > threshold) active--;
    }
    progress.style.transform = `scaleX(${Math.min(1, Math.max(0, progressRatio))})`;
    if (active === current) return;
    current = active;
    links.forEach((link, i) => {
      if (i === active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  window.addEventListener('scroll', updatePosition, { passive: true });
  window.addEventListener('resize', updatePosition);
  updatePosition();
}

function setupBenchmarks() {
  const picker = document.querySelector('.model-picker');
  const buttons = picker.querySelectorAll('button');
  const charts = document.querySelector('.benchmarks');
  const rows = [...charts.querySelectorAll('tbody tr')];
  let ready = false;

  // The default comparison remains readable without scripts.
  for (const row of rows) {
    row.dataset.gemini = `${row.querySelector('.base').textContent} ${row.querySelector('.ledger').textContent}`;
  }

  function showModel(button) {
    const model = button.dataset.model;
    for (const option of buttons) option.setAttribute('aria-pressed', String(option === button));
    for (const row of rows) {
      const [base, ledger] = row.dataset[model].split(' ');
      row.querySelector('.base').textContent = base;
      row.querySelector('.ledger').textContent = ledger;
      row.style.setProperty('--base', base + '%');
      row.style.setProperty('--ledger', ledger + '%');
    }
    ready = true;
  }

  buttons.forEach(button => button.addEventListener('click', () => showModel(button)));
  picker.hidden = false;
  const observer = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    if (!ready) showModel(buttons[0]);
    observer.disconnect();
  });
  observer.observe(charts);
}

function setupTrace() {
  const steps = document.querySelectorAll('.trace-steps button');
  const figure = document.querySelector('.qualitative-figure');
  const regions = [[16.5, 13.5], [30, 18], [49.5, 40.5], [90, 6.5]];
  steps.forEach((step, i) => {
    step.addEventListener('click', () => {
      steps.forEach(option => option.setAttribute('aria-pressed', String(option === step)));
      const [top, height] = regions[i];
      figure.style.setProperty('--top', top + '%');
      figure.style.setProperty('--height', height + '%');
    });
  });
}

function setupFigures() {
  const viewer = document.querySelector('.figure-viewer');
  if (!viewer.showModal) return;
  const zoom = viewer.querySelector('.zoom-figure');
  const image = viewer.querySelector('img');
  const scroll = viewer.querySelector('.viewer-scroll');

  function setZoom(enabled, x = .5, y = .5) {
    viewer.classList.toggle('zoomed', enabled);
    zoom.setAttribute('aria-pressed', String(enabled));
    zoom.textContent = enabled ? 'Zoom out' : 'Zoom in';
    scroll.scrollLeft = x * image.offsetWidth - scroll.clientWidth / 2;
    scroll.scrollTop = y * image.offsetHeight - scroll.clientHeight / 2;
  }

  document.querySelectorAll('.figure-link').forEach(link => {
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const preview = link.querySelector('img');
      const ratio = preview.naturalWidth / preview.naturalHeight;
      image.style.setProperty('--figure-ratio', ratio || preview.width / preview.height);
      image.src = link.href;
      image.alt = preview.alt;
      setZoom(false);
      viewer.showModal();
    });
  });
  zoom.addEventListener('click', () => setZoom(!viewer.classList.contains('zoomed')));
  // Touch devices pan natively. On desktop, drag to read across a wide figure.
  image.draggable = false;
  let start;
  image.addEventListener('pointerdown', event => {
    if (event.pointerType !== 'mouse' || event.button !== 0) return;
    start = null;
    if (!viewer.classList.contains('zoomed')) return;
    start = { x: event.clientX, y: event.clientY, left: scroll.scrollLeft, top: scroll.scrollTop };
    image.setPointerCapture(event.pointerId);
  });
  image.addEventListener('pointermove', event => {
    if (!start || !image.hasPointerCapture(event.pointerId)) return;
    const dx = event.clientX - start.x;
    const dy = event.clientY - start.y;
    if (Math.hypot(dx, dy) < 4) return;
    viewer.classList.add('panning');
    scroll.scrollTo(start.left - dx, start.top - dy);
  });
  image.addEventListener('lostpointercapture', () => { start = null; });
  image.addEventListener('pointercancel', () => viewer.classList.remove('panning'));
  image.addEventListener('click', event => {
    if (viewer.classList.contains('panning')) {
      viewer.classList.remove('panning');
      return;
    }
    setZoom(!viewer.classList.contains('zoomed'),
      event.offsetX / image.offsetWidth, event.offsetY / image.offsetHeight);
  });
  viewer.querySelector('.close-figure').addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => {
    if (event.target === viewer) viewer.close();
  });
}

function setupCopy() {
  const button = document.querySelector('#copy-bibtex');
  const label = button.querySelector('span');
  const citation = document.querySelector('#bibtex-code');
  let reset;

  button.addEventListener('click', async () => {
    let copied = false;
    try {
      await navigator.clipboard.writeText(citation.textContent.trim());
      copied = true;
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(citation);
      try {
        copied = document.execCommand('copy');
      } catch {
        // Leave the text selected for manual copying.
      }
      if (copied) selection.removeAllRanges();
    }

    clearTimeout(reset);
    button.classList.toggle('is-copied', copied);
    label.textContent = copied ? 'Copied' : 'Text selected';
    reset = setTimeout(() => {
      label.textContent = 'Copy BibTeX';
      button.classList.remove('is-copied');
    }, 2000);
  });
}

setupNavigation();
setupTimeline();
setupBenchmarks();
setupTrace();
setupFigures();
setupCopy();
