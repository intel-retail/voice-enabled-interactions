import { useState } from 'react';
import { addCollection, Icon } from '@iconify/react';
import categoryIconData from '../../assets/category-icons.json';

// ---------------------------------------------------------------------------
// Offline category imagery.
//
// Uses a small hand-picked subset of the Noto Emoji set (@iconify-json/noto),
// pre-extracted at dev time into src/assets/category-icons.json (~30 KB for
// 7 icons vs. the ~25 MB full collection) and bundled with the app — no CDN,
// no network calls, works fully air-gapped. @iconify/react renders the raw
// SVG bodies registered via addCollection, so there is zero runtime fetch.
// ---------------------------------------------------------------------------

const CATEGORY_ICON_NAME: Record<string, string> = {
  burgers: 'hamburger',
  pizza: 'pizza',
  wraps: 'burrito',
  sides: 'french-fries',
  beverages: 'cup-with-straw',
  desserts: 'shortcake',
  // Ranger Burgers (configs/menus/ranger-burgers)
  chicken: 'sandwich',
  nuggets: 'poultry-leg',
  meals: 'takeout-box',
  breakfast: 'cooking',
  kids: 'teddy-bear',
};
const DEFAULT_ICON_NAME = 'fork-and-knife-with-plate';

// ---------------------------------------------------------------------------
// Per-item imagery.
//
// A single shared icon per category (e.g. one hamburger for every burger)
// made every card in a section look identical. Each product now resolves to
// its own icon: an explicit product_id override where we want a precise
// match (e.g. "Aloo Tikki Burger" → potato), then a name-keyword fallback,
// then a deterministic per-category rotation (hash of product_id) so any
// future/unmapped item still gets visual variety instead of collapsing back
// to one repeated icon. All icons are Apache-2.0 Noto Emoji — free to use,
// not copyrighted/branded artwork.
// ---------------------------------------------------------------------------

/** Exact icon for specific catalogue items, keyed by item name. Product ids repeat across
 * menus (DESSERT-001 is a brownie on QuickBite and a shake on Ranger Burgers), names do not. */
const PRODUCT_ICON_OVERRIDE: Record<string, string> = {
  'Crispy Veg Patty Burger': 'falafel',
  'Paneer Tikka Burger': 'cheese-wedge',
  'Aloo Tikki Burger': 'potato',
  'Double Stack Veg': 'hamburger',
  'Classic Chicken Burger': 'poultry-leg',
  'Spicy Chicken Crunch Burger': 'hot-pepper',
  'Double Chicken Tower': 'meat-on-bone',
  'Paneer Bhurji Kathi Roll': 'stuffed-flatbread',
  'Mixed Veg Fajita Wrap': 'burrito',
  'Chicken Tikka Kathi Roll': 'taco',
  'Peri Peri Chicken Wrap': 'sandwich',
  'Margherita Pizza': 'pizza',
  'Paneer Makhani Pizza': 'cheese-wedge',
  'Chicken BBQ Pizza': 'poultry-leg',
  'Pepperoni-Style Chicken Pizza': 'meat-on-bone',
  'Classic French Fries': 'french-fries',
  'Peri Peri Fries': 'hot-pepper',
  'Onion Rings': 'onion',
  'Garlic Bread': 'garlic',
  'Pepsi': 'tumbler-glass',
  '7UP': 'cup-with-straw',
  'Mango Lassi': 'mango',
  'Cold Coffee': 'hot-beverage',
  'Fresh Lime Soda': 'lime',
  'Chocolate Brownie': 'chocolate-bar',
  'Vanilla Soft Serve': 'ice-cream',
};

/** Keyword → icon, checked in order, for items not in the explicit override map above. */
const NAME_KEYWORD_ICON: Array<[RegExp, string]> = [
  // Ranger Burgers names first: they would otherwise hit the generic rules below
  // ("Chocolate Shake" is a shake, not a chocolate bar).
  [/kids meal/i, 'teddy-bear'],
  [/nugget meal/i, 'takeout-box'],
  [/strawberry/i, 'strawberry'],
  [/banana/i, 'banana'],
  [/shake/i, 'glass-of-milk'],
  [/soft.?serve|cone/i, 'soft-ice-cream'],
  [/sundae/i, 'shaved-ice'],
  [/peach|cobbler/i, 'peach'],
  [/apple/i, 'red-apple'],
  [/pie\b/i, 'pie'],
  [/pancake/i, 'pancakes'],
  [/hash/i, 'potato'],
  [/\begg\b/i, 'egg'],
  [/biscuit|sunrise/i, 'cooking'],
  [/bacon/i, 'bacon'],
  [/fire|blaze|chile/i, 'fire'],
  [/nugget/i, 'poultry-leg'],
  [/burger|double/i, 'hamburger'],
  [/salad/i, 'green-salad'],
  [/iced tea/i, 'ice'],
  [/fountain|water/i, 'cup-with-straw'],
  [/paneer/i, 'cheese-wedge'],
  [/(chicken|meat)/i, 'poultry-leg'],
  [/(spicy|peri peri|pepperoni)/i, 'hot-pepper'],
  [/aloo|potato/i, 'potato'],
  [/(taco)/i, 'taco'],
  [/burrito|fajita/i, 'burrito'],
  [/roll|kathi|flatbread/i, 'stuffed-flatbread'],
  [/wrap|sandwich/i, 'sandwich'],
  [/pizza/i, 'pizza'],
  [/fries/i, 'french-fries'],
  [/onion/i, 'onion'],
  [/garlic/i, 'garlic'],
  [/mango/i, 'mango'],
  [/lime/i, 'lime'],
  [/coffee/i, 'hot-beverage'],
  [/(cola|soda|pepsi|7up|fizz)/i, 'tumbler-glass'],
  [/chocolate/i, 'chocolate-bar'],
  [/(vanilla|ice cream|soft serve)/i, 'ice-cream'],
];

/** Per-category pool used as a last-resort deterministic fallback so unmapped items still vary. */
const CATEGORY_ICON_POOL: Record<string, string[]> = {
  burgers: ['hamburger', 'cheese-wedge', 'poultry-leg', 'meat-on-bone', 'falafel', 'potato', 'sandwich'],
  pizza: ['pizza', 'cheese-wedge', 'poultry-leg', 'meat-on-bone'],
  wraps: ['stuffed-flatbread', 'burrito', 'taco', 'sandwich'],
  sides: ['french-fries', 'hot-pepper', 'onion', 'garlic'],
  beverages: ['tumbler-glass', 'cup-with-straw', 'mango', 'hot-beverage', 'lime'],
  desserts: ['chocolate-bar', 'ice-cream', 'shortcake'],
};

/** Small stable string hash (djb2) — deterministic across renders/reloads for a given product_id. */
function stableHash(value: string): number {
  let hash = 5381;
  for (let i = 0; i < value.length; i++) {
    hash = (hash * 33) ^ value.charCodeAt(i);
  }
  return Math.abs(hash);
}

/** Resolves the icon name for one specific menu item, never the same shared per-category icon. */
function resolveItemIconName(productId: string, name: string, category: string): string {
  const override = PRODUCT_ICON_OVERRIDE[name] ?? PRODUCT_ICON_OVERRIDE[name.replace(/\s*\([^)]*\)\s*$/, '')];
  if (override) return override;

  const keywordMatch = NAME_KEYWORD_ICON.find(([pattern]) => pattern.test(name));
  if (keywordMatch) return keywordMatch[1];

  const pool = CATEGORY_ICON_POOL[category];
  if (pool && pool.length > 0) {
    return pool[stableHash(productId || name) % pool.length];
  }
  return CATEGORY_ICON_NAME[category] ?? DEFAULT_ICON_NAME;
}

// Registered once at module load — statically bundled, no runtime fetch.
addCollection(categoryIconData);

interface CategoryImageProps {
  /** Product category key, e.g. 'burgers'. Falls back to a generic plate icon. */
  category: string;
  /** Stable product identifier — enables a precise per-item icon override. */
  productId?: string;
  /** Product/item name — used for keyword-based icon matching when no productId override exists. */
  itemName?: string;
  /** Emoji to show if the icon set fails to render for any reason. */
  fallbackEmoji?: string;
  className?: string;
  size?: number;
}

/**
 * Renders a small illustrative image for a menu item or category. When
 * `productId`/`itemName` are given (item cards), each item resolves to its
 * own distinct icon instead of one icon shared by the whole category.
 * Section headers can omit them to keep showing the category-level icon.
 * Falls back to an emoji glyph so an unknown/future category or item never
 * breaks the layout.
 */
export function CategoryImage({
  category,
  productId,
  itemName,
  fallbackEmoji = '🍽',
  className,
  size = 28,
}: CategoryImageProps) {
  const [failed, setFailed] = useState(false);

  const iconName =
    productId || itemName
      ? resolveItemIconName(productId ?? '', itemName ?? '', category)
      : (CATEGORY_ICON_NAME[category] ?? DEFAULT_ICON_NAME);

  if (failed) {
    return (
      <span className={className} style={{ fontSize: size }} role="img" aria-label={category}>
        {fallbackEmoji}
      </span>
    );
  }

  return (
    <Icon
      icon={`noto:${iconName}`}
      width={size}
      height={size}
      className={className}
      aria-label={category}
      onError={() => setFailed(true)}
    />
  );
}

export default CategoryImage;
