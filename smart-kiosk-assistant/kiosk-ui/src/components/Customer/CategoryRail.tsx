import { CategoryImage } from '../common/CategoryImage';
import type { GroupedCategory } from '../../menu/categories';

interface CategoryRailProps {
  categories: GroupedCategory[];
  /** The category the menu is filtered to, or null for "All items". */
  activeKey: string | null;
  onSelect: (key: string | null) => void;
}

const BASE =
  'flex shrink-0 items-center gap-2.5 rounded-xl border px-3.5 py-3 text-left transition-colors duration-150 focus:outline-none focus-visible:ring-2 focus-visible:ring-intel-blue/40 lg:w-full';
const ON = 'border-intel-blue bg-blue-50 text-intel-blue shadow-sm';
const OFF = 'border-gray-200 bg-white text-gray-600 hover:border-intel-blue/40 hover:bg-blue-50/40';

/**
 * Category filter rail. "All items" shows the whole menu; a category button
 * shows only that category. The customer screen is voice-only for ordering
 * (see AskBar), so a tap never changes the cart. Renders as a vertical rail
 * in landscape (the primary 1920x1080 kiosk layout) and as a horizontal
 * snap-scroll strip on narrow or portrait screens (see CustomerApp).
 */
export function CategoryRail({ categories, activeKey, onSelect }: CategoryRailProps) {
  const allActive = activeKey === null;
  return (
    <nav
      aria-label="Menu categories"
      className="flex gap-2 overflow-x-auto lg:flex-col lg:overflow-visible lg:gap-1.5 lg:overflow-y-auto"
    >
      <button
        type="button"
        onClick={() => onSelect(null)}
        aria-pressed={allActive}
        className={`${BASE} ${allActive ? ON : OFF}`}
      >
        <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
          <rect x="3" y="3" width="7" height="7" rx="1.5" />
          <rect x="14" y="3" width="7" height="7" rx="1.5" />
          <rect x="3" y="14" width="7" height="7" rx="1.5" />
          <rect x="14" y="14" width="7" height="7" rx="1.5" />
        </svg>
        <span className="text-sm font-semibold whitespace-nowrap">All items</span>
      </button>
      {categories.map((cat) => {
        const isActive = cat.key === activeKey;
        return (
          <button
            key={cat.key}
            type="button"
            onClick={() => onSelect(cat.key)}
            aria-pressed={isActive}
            className={`${BASE} ${isActive ? ON : OFF}`}
          >
            <CategoryImage category={cat.key} fallbackEmoji={cat.icon} size={26} />
            <span className="text-sm font-semibold whitespace-nowrap">{cat.label}</span>
          </button>
        );
      })}
    </nav>
  );
}

export default CategoryRail;
