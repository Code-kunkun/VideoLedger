document.addEventListener('DOMContentLoaded', () => {
  const button = document.querySelector('#copy-bibtex');
  const citation = document.querySelector('#bibtex-code');

  if (!button || !citation) {
    return;
  }

  const showCopiedState = () => {
    const label = button.querySelector('span');
    const icon = button.querySelector('i');

    label.textContent = 'Copied';
    icon.className = 'fas fa-check';
    button.classList.add('is-copied');
    button.setAttribute('aria-label', 'BibTeX citation copied');

    window.setTimeout(() => {
      label.textContent = 'Copy BibTeX';
      icon.className = 'far fa-copy';
      button.classList.remove('is-copied');
      button.setAttribute('aria-label', 'Copy BibTeX citation');
    }, 1800);
  };

  const fallbackCopy = (text) => {
    const textArea = document.createElement('textarea');
    textArea.value = text;
    textArea.setAttribute('readonly', '');
    textArea.style.position = 'fixed';
    textArea.style.opacity = '0';
    document.body.appendChild(textArea);
    textArea.select();

    const copied = document.execCommand('copy');
    textArea.remove();
    return copied;
  };

  button.addEventListener('click', async () => {
    const text = citation.textContent.trim();

    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
      } else if (!fallbackCopy(text)) {
        throw new Error('Clipboard API unavailable');
      }
      showCopiedState();
    } catch {
      if (fallbackCopy(text)) {
        showCopiedState();
      } else {
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(citation);
        selection.removeAllRanges();
        selection.addRange(range);

        const label = button.querySelector('span');
        const icon = button.querySelector('i');
        label.textContent = 'Press Ctrl/Cmd+C';
        icon.className = 'far fa-copy';
      }
    }
  });
});
