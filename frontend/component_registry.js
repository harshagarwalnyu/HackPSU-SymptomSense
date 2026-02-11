/**
 * Component Registry
 * Maps backend component types to rendering functions.
 */

// Registry mapping component type strings to render functions
const registry = {
    'confidence_bar': renderConfidenceBar,
    'source_card': renderSourceCard,
    'chart': renderChart, // Example placeholder
};

/**
 * Renders a dynamic component based on its type.
 * @param {object} component - The component data { type, props }.
 * @param {HTMLElement} container - The container to append the component to.
 */
export function renderComponent(component, container) {
    const renderFn = registry[component.type];
    if (renderFn) {
        try {
            const element = renderFn(component.props);
            if (element) {
                container.appendChild(element);
            }
        } catch (e) {
            console.error(`Error rendering component ${component.type}:`, e);
            const errorDiv = document.createElement('div');
            errorDiv.className = 'component-error';
            errorDiv.textContent = `Error loading ${component.type}`;
            container.appendChild(errorDiv);
        }
    } else {
        console.warn(`Unknown component type: ${component.type}`);
    }
}

/**
 * Renders a visual confidence bar.
 * @param {object} props - { level: number, label: string }
 * @returns {HTMLElement}
 */
function renderConfidenceBar(props) {
    const { level, label } = props; // level 0-1
    const wrapper = document.createElement('div');
    wrapper.className = 'widget-confidence-bar';

    const header = document.createElement('div');
    header.className = 'widget-header';
    header.innerHTML = `<strong>${label || 'Confidence'}</strong> <span>${(level * 100).toFixed(0)}%</span>`;

    const barContainer = document.createElement('div');
    barContainer.className = 'bar-bg';

    const barFill = document.createElement('div');
    barFill.className = 'bar-fill';
    barFill.style.width = `${level * 100}%`;

    // Color coding
    if (level > 0.8) barFill.classList.add('high');
    else if (level > 0.5) barFill.classList.add('medium');
    else barFill.classList.add('low');

    barContainer.appendChild(barFill);
    wrapper.appendChild(header);
    wrapper.appendChild(barContainer);

    return wrapper;
}

/**
 * Renders a source citation card.
 * @param {object} props - { title: string, snippet: string, url: string, date: string }
 * @returns {HTMLElement}
 */
function renderSourceCard(props) {
    const { title, snippet, url, date } = props;
    const card = document.createElement('div');
    card.className = 'widget-source-card';

    const link = document.createElement('a');
    link.href = url;
    link.target = '_blank';
    link.className = 'source-link';

    const titleEl = document.createElement('div');
    titleEl.className = 'source-title';
    titleEl.textContent = title || 'Unknown Source';

    const metaEl = document.createElement('div');
    metaEl.className = 'source-meta';
    metaEl.textContent = date ? `Pending • ${date}` : 'External Source'; // "Pending" is a placeholder for status

    const snippetEl = document.createElement('div');
    snippetEl.className = 'source-snippet';
    snippetEl.textContent = snippet || '';

    link.appendChild(titleEl);
    link.appendChild(metaEl);
    link.appendChild(snippetEl);
    card.appendChild(link);

    return card;
}

/**
 * Placeholder for chart rendering (would use Chart.js etc.)
 */
function renderChart(props) {
    const div = document.createElement('div');
    div.className = 'widget-chart-placeholder';
    div.textContent = `[Chart: ${props.title}]`;
    return div;
}
