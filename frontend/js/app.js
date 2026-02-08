/**
 * Neurovex – Shared frontend logic
 * EEG animation, mode toggle, session status, dark mode, feedback form, contact form
 */

(function () {
  'use strict';

  var prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var THEME_KEY = 'neurovex-theme';

  function ready(fn) {
    if (document.readyState !== 'loading') fn();
    else document.addEventListener('DOMContentLoaded', fn);
  }

  function initPageReady() {
    document.body.classList.add('ready');
  }

  function initDarkMode() {
    var root = document.documentElement;
    var saved = localStorage.getItem(THEME_KEY);
    var isDark = saved === 'dark' || (!saved && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
    function apply(dark) {
      root.setAttribute('data-theme', dark ? 'dark' : 'light');
      try { localStorage.setItem(THEME_KEY, dark ? 'dark' : 'light'); } catch (e) {}
    }
    apply(isDark);
    var btn = document.getElementById('darkModeToggle');
    if (btn) {
      btn.addEventListener('click', function () {
        isDark = !isDark;
        apply(isDark);
      });
    }
  }

  function initEEG(pathEl) {
    if (!pathEl || prefersReducedMotion) return;
    var width = 1000;
    var height = 180;
    var baseY = height / 2;
    var amplitude = 22;
    var t = 0;
    var freq = 0.6; // ~0.6 Hz for calm motion
    var points = [];
    var step = 8;

    function tick() {
      points.length = 0;
      for (var x = 0; x <= width; x += step) {
        var normalized = x / width;
        var y = baseY
          + Math.sin(2 * Math.PI * normalized * 3 + t) * amplitude * 0.5
          + Math.sin(2 * Math.PI * normalized * 7 + t * 0.8) * amplitude * 0.25
          + Math.sin(2 * Math.PI * normalized * 1 + t * 0.5) * amplitude * 0.35;
        points.push(x + ',' + y);
      }
      pathEl.setAttribute('d', 'M' + points.join(' L'));
      t += 0.006 * freq;
      if (t > Math.PI * 2) t -= Math.PI * 2;
      requestAnimationFrame(tick);
    }
    tick();
  }

  function initModeToggle(labelEl, btnEl) {
    if (!labelEl || !btnEl) return;
    var modes = ['Demo Mode', 'Research Mode'];
    var idx = 0;
    btnEl.addEventListener('click', function () {
      idx = 1 - idx;
      labelEl.textContent = modes[idx];
      btnEl.setAttribute('aria-pressed', idx === 1 ? 'true' : 'false');
    });
    btnEl.setAttribute('aria-pressed', 'false');
  }

  function initSessionStatus(statusEl) {
    if (!statusEl) return;
    // Demo: start as disconnected; could be toggled by "hardware"
    var connected = false;
    var recording = false;
    function update() {
      statusEl.classList.toggle('connected', connected);
      statusEl.classList.toggle('recording', recording);
      var conn = connected ? 'Connected' : 'Disconnected';
      var rec = recording ? 'Recording' : 'Idle';
      var span = statusEl.querySelector('.status-text');
      if (span) span.textContent = conn + ' · ' + rec;
    }
    update();
    // Expose for demo: window.neurovexSetConnected(true/false), etc.
    window.neurovexSetConnected = function (v) { connected = !!v; update(); };
    window.neurovexSetRecording = function (v) { recording = !!v; update(); };
  }

  function initTooltips() {
    document.querySelectorAll('.tooltip-trigger').forEach(function (el) {
      el.addEventListener('keydown', function (e) {
        if (e.key === 'Escape') {
          el.blur();
        }
      });
    });
  }

  function initContactForm() {
    var form = document.querySelector('.contact-form');
    if (!form) return;
    form.addEventListener('submit', function (e) {
      e.preventDefault();
      var btn = form.querySelector('button[type="submit"]');
      var t = btn.textContent;
      btn.textContent = 'Sent';
      btn.disabled = true;
      setTimeout(function () {
        btn.textContent = t;
        btn.disabled = false;
      }, 2000);
    });
  }

  function initFeedbackForm() {
    var form = document.getElementById('feedbackForm');
    var msg = document.getElementById('feedbackMessage');
    if (!form || !msg) return;
    form.addEventListener('submit', function (e) {
      e.preventDefault();
      msg.classList.add('show');
      msg.classList.remove('error');
      msg.textContent = 'Thank you. Your feedback has been submitted.';
      var btn = form.querySelector('button[type="submit"]');
      if (btn) {
        btn.disabled = true;
        setTimeout(function () { btn.disabled = false; }, 2000);
      }
      setTimeout(function () { msg.classList.remove('show'); }, 5000);
    });
  }

  ready(function () {
    initPageReady();
    initDarkMode();
    var path = document.getElementById('eegPath');
    if (path) initEEG(path);
    initModeToggle(document.getElementById('modeLabel'), document.getElementById('modeBtn'));
    initSessionStatus(document.getElementById('sessionStatus'));
    initTooltips();
    initContactForm();
    initFeedbackForm();
  });
})();
