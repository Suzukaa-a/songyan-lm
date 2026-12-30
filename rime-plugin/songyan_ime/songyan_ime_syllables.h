// Original Songyan implementation; GPL-3.0-only (see repository LICENSE).
// Unified syllable inventories (416 Mandarin + 672 toneless LSHK Jyutping),
// all 6 Double Pinyin layouts, 9-key digit trie, 11 fuzzy pinyin presets,
// QWERTY spatial typo geometry, and fail-closed schema routing.
#ifndef SONGYAN_IME_SYLLABLES_H_
#define SONGYAN_IME_SYLLABLES_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace songyan::ime {

enum class InputMode : uint8_t {
  kPinyin26 = 0,
  kDoublePinyin = 1,
  kT9NineKey = 2,
  kJyutping = 3,
};

enum class DoublePinyinLayout : uint8_t {
  kXiaohe = 0,     // songyan_flypy
  kZiranma = 1,    // songyan_double_pinyin
  kMicrosoft = 2,  // songyan_mspy
  kAbc = 3,        // Intelligent ABC
  kSogou = 4,      // Sogou
  kZiguang = 5,    // Ziguang / Unispim
};

// Bitmask matching the 11 independent fuzzy presets in songyan_algebra.yaml.
enum FuzzyFlag : uint32_t {
  kFuzzyNone = 0u,
  kFuzzyZhZ = 1u << 0,
  kFuzzyChC = 1u << 1,
  kFuzzyShS = 1u << 2,
  kFuzzyNL = 1u << 3,
  kFuzzyRL = 1u << 4,
  kFuzzyFH = 1u << 5,
  kFuzzyAnAng = 1u << 6,    // Plain -an/-ang only (excludes -ian/-uan).
  kFuzzyEnEng = 1u << 7,
  kFuzzyInIng = 1u << 8,
  kFuzzyIanIang = 1u << 9,
  kFuzzyUanUang = 1u << 10,
  kFuzzyAll = (1u << 11) - 1u,
};

// Languages supported by the active phonetic scheme.
enum AllowedPack : uint8_t {
  kPackNone = 0u,
  kPackCmn = 1u << 0,
  kPackYue = 1u << 1,
  kPackEn = 1u << 2,
};

struct SchemaRoute {
  bool handled = false;  // False => fail closed to native librime.
  InputMode mode = InputMode::kPinyin26;
  DoublePinyinLayout dp_layout = DoublePinyinLayout::kXiaohe;
  uint8_t allowed_packs = kPackCmn | kPackEn;
};

// Maps Songyan recipe schemas to native songyan_ime frontends and language pack
// routing. Unknown / third-party RIME schemas fail closed (handled = false).
inline SchemaRoute RouteSongyanSchema(std::string_view schema_id, bool is_t9_layout = false) {
  SchemaRoute route;
  if (schema_id == "songyan_pinyin") {
    route.handled = true;
    route.mode = is_t9_layout ? InputMode::kT9NineKey : InputMode::kPinyin26;
    route.allowed_packs = kPackCmn | kPackEn;
    return route;
  }
  // A double-pinyin telephone pair encodes an initial and a final. The
  // generated prism preserves that mapping; the Mandarin digit trie cannot.
  if (is_t9_layout) return route;
  if (schema_id == "songyan_flypy") {
    route.handled = true;
    route.mode = InputMode::kDoublePinyin;
    route.dp_layout = DoublePinyinLayout::kXiaohe;
    route.allowed_packs = kPackCmn | kPackEn;
    return route;
  }
  if (schema_id == "songyan_double_pinyin") {
    route.handled = true;
    route.mode = InputMode::kDoublePinyin;
    route.dp_layout = DoublePinyinLayout::kZiranma;
    route.allowed_packs = kPackCmn | kPackEn;
    return route;
  }
  if (schema_id == "songyan_mspy") {
    route.handled = true;
    route.mode = InputMode::kDoublePinyin;
    route.dp_layout = DoublePinyinLayout::kMicrosoft;
    route.allowed_packs = kPackCmn | kPackEn;
    return route;
  }
  if (schema_id == "songyan_abc") {
    route.handled = true;
    route.mode = InputMode::kDoublePinyin;
    route.dp_layout = DoublePinyinLayout::kAbc;
    route.allowed_packs = kPackCmn | kPackEn;
    return route;
  }
  if (schema_id == "songyan_sogou") {
    route.handled = true;
    route.mode = InputMode::kDoublePinyin;
    route.dp_layout = DoublePinyinLayout::kSogou;
    route.allowed_packs = kPackCmn | kPackEn;
    return route;
  }
  if (schema_id == "songyan_ziguang") {
    route.handled = true;
    route.mode = InputMode::kDoublePinyin;
    route.dp_layout = DoublePinyinLayout::kZiguang;
    route.allowed_packs = kPackCmn | kPackEn;
    return route;
  }
  if (schema_id == "songyan_jyutping") {
    route.handled = true;
    route.mode = InputMode::kJyutping;
    route.allowed_packs = kPackYue | kPackCmn | kPackEn;
    return route;
  }
  return route;  // Fail closed to librime for third-party/custom schemas.
}

inline bool IsJyutpingMode(InputMode mode) { return mode == InputMode::kJyutping; }

inline constexpr size_t kMaxSyllableKeys = 6;
inline constexpr uint16_t kInvalidSyllableId = 0xFFFFu;

// -----------------------------------------------------------------------------
// Canonical Mandarin 416-syllable table (sorted lexicographically).
// -----------------------------------------------------------------------------

struct MandarinSyllableSpec {
  const char* spelling;
  const char* digits;
  uint16_t common_rank;  // 0 = highest corpus frequency in songyan_pinyin.
  uint8_t initial_len;   // 0 (zero-initial), 1, or 2 (zh/ch/sh).
};

inline constexpr MandarinSyllableSpec kMandarinSyllables[] = {
    {"a","2",69u,0u}, {"ai","24",153u,0u}, {"an","26",150u,0u}, {"ang","264",381u,0u},
    {"ao","26",299u,0u}, {"ba","22",65u,1u}, {"bai","224",171u,1u}, {"ban","226",113u,1u},
    {"bang","2264",249u,1u}, {"bao","226",105u,1u}, {"bei","234",103u,1u}, {"ben","236",134u,1u},
    {"beng","2364",374u,1u}, {"bi","24",86u,1u}, {"bian","2426",131u,1u}, {"biao","2426",158u,1u},
    {"bie","243",184u,1u}, {"bin","246",355u,1u}, {"bing","2464",146u,1u}, {"bo","26",209u,1u},
    {"bu","28",3u,1u}, {"ca","22",383u,1u}, {"cai","224",129u,1u}, {"can","226",224u,1u},
    {"cang","2264",332u,1u}, {"cao","226",284u,1u}, {"ce","23",256u,1u}, {"cen","236",401u,1u},
    {"ceng","2364",275u,1u}, {"cha","242",203u,2u}, {"chai","2424",357u,2u}, {"chan","2426",220u,2u},
    {"chang","24264",98u,2u}, {"chao","2426",228u,2u}, {"che","243",207u,2u}, {"chen","2436",273u,2u},
    {"cheng","24364",66u,2u}, {"chi","244",132u,2u}, {"chong","24664",229u,2u}, {"chou","2468",305u,2u},
    {"chu","248",55u,2u}, {"chua","2482",407u,2u}, {"chuai","24824",394u,2u}, {"chuan","24826",214u,2u},
    {"chuang","248264",265u,2u}, {"chui","2484",351u,2u}, {"chun","2486",276u,2u}, {"chuo","2486",389u,2u},
    {"ci","24",109u,1u}, {"cong","2664",180u,1u}, {"cou","268",382u,1u}, {"cu","28",344u,1u},
    {"cuan","2826",393u,1u}, {"cui","284",343u,1u}, {"cun","286",243u,1u}, {"cuo","286",231u,1u},
    {"da","32",23u,1u}, {"dai","324",128u,1u}, {"dan","326",46u,1u}, {"dang","3264",133u,1u},
    {"dao","326",21u,1u}, {"de","33",1u,1u}, {"dei","334",317u,1u}, {"den","336",405u,1u},
    {"deng","3364",137u,1u}, {"di","34",52u,1u}, {"dia","342",402u,1u}, {"dian","3426",53u,1u},
    {"diao","3426",258u,1u}, {"die","343",340u,1u}, {"ding","3464",138u,1u}, {"diu","348",375u,1u},
    {"dong","3664",107u,1u}, {"dou","368",76u,1u}, {"du","38",125u,1u}, {"duan","3826",194u,1u},
    {"dui","384",85u,1u}, {"dun","386",319u,1u}, {"duo","386",79u,1u}, {"e","3",264u,0u},
    {"ei","34",400u,0u}, {"en","36",248u,0u}, {"eng","364",409u,0u}, {"er","37",47u,0u},
    {"fa","32",74u,1u}, {"fan","326",142u,1u}, {"fang","3264",89u,1u}, {"fei","334",144u,1u},
    {"fen","336",112u,1u}, {"feng","3364",181u,1u}, {"fiao","3426",411u,1u}, {"fo","36",377u,1u},
    {"fou","368",311u,1u}, {"fu","38",78u,1u}, {"ga","42",362u,1u}, {"gai","424",143u,1u},
    {"gan","426",117u,1u}, {"gang","4264",236u,1u}, {"gao","426",122u,1u}, {"ge","43",10u,1u},
    {"gei","434",185u,1u}, {"gen","436",202u,1u}, {"geng","4364",189u,1u}, {"gong","4664",57u,1u},
    {"gou","468",187u,1u}, {"gu","48",140u,1u}, {"gua","482",328u,1u}, {"guai","4824",315u,1u},
    {"guan","4826",102u,1u}, {"guang","48264",217u,1u}, {"gui","484",204u,1u}, {"gun","486",378u,1u},
    {"guo","486",15u,1u}, {"ha","42",19u,1u}, {"hai","424",36u,1u}, {"han","426",230u,1u},
    {"hang","4264",266u,1u}, {"hao","426",26u,1u}, {"he","43",30u,1u}, {"hei","434",244u,1u},
    {"hen","436",110u,1u}, {"heng","4364",330u,1u}, {"hm","46",413u,1u}, {"hng","464",414u,1u},
    {"hong","4664",261u,1u}, {"hou","468",35u,1u}, {"hu","48",147u,1u}, {"hua","482",68u,1u},
    {"huai","4824",298u,1u}, {"huan","4826",127u,1u}, {"huang","48264",262u,1u}, {"hui","484",40u,1u},
    {"hun","486",270u,1u}, {"huo","486",106u,1u}, {"ji","54",8u,1u}, {"jia","542",38u,1u},
    {"jian","5426",32u,1u}, {"jiang","54264",139u,1u}, {"jiao","5426",104u,1u}, {"jie","543",41u,1u},
    {"jin","546",51u,1u}, {"jing","5464",50u,1u}, {"jiong","54664",397u,1u}, {"jiu","548",17u,1u},
    {"ju","58",97u,1u}, {"juan","5826",348u,1u}, {"jue","583",116u,1u}, {"jun","586",235u,1u},
    {"ka","52",274u,1u}, {"kai","524",130u,1u}, {"kan","526",60u,1u}, {"kang","5264",300u,1u},
    {"kao","526",191u,1u}, {"ke","53",22u,1u}, {"kei","534",408u,1u}, {"ken","536",304u,1u},
    {"keng","5364",368u,1u}, {"kong","5664",219u,1u}, {"kou","568",232u,1u}, {"ku","58",254u,1u},
    {"kua","582",349u,1u}, {"kuai","5824",192u,1u}, {"kuan","5826",293u,1u}, {"kuang","58264",238u,1u},
    {"kui","584",341u,1u}, {"kun","586",338u,1u}, {"kuo","586",283u,1u}, {"la","52",172u,1u},
    {"lai","524",45u,1u}, {"lan","526",247u,1u}, {"lang","5264",291u,1u}, {"lao","526",156u,1u},
    {"le","53",5u,1u}, {"lei","534",197u,1u}, {"leng","5364",321u,1u}, {"li","54",16u,1u},
    {"lia","542",365u,1u}, {"lian","5426",141u,1u}, {"liang","54264",119u,1u}, {"liao","5426",165u,1u},
    {"lie","543",260u,1u}, {"lin","546",255u,1u}, {"ling","5464",166u,1u}, {"liu","548",177u,1u},
    {"lo","56",366u,1u}, {"long","5664",297u,1u}, {"lou","568",310u,1u}, {"lu","58",159u,1u},
    {"luan","5826",333u,1u}, {"lun","586",225u,1u}, {"luo","586",208u,1u}, {"lv","58",205u,1u},
    {"lve","583",334u,1u}, {"ma","62",64u,1u}, {"mai","624",198u,1u}, {"man","626",221u,1u},
    {"mang","6264",327u,1u}, {"mao","626",241u,1u}, {"me","63",34u,1u}, {"mei","634",27u,1u},
    {"men","636",63u,1u}, {"meng","6364",263u,1u}, {"mi","64",210u,1u}, {"mian","6426",121u,1u},
    {"miao","6426",295u,1u}, {"mie","643",371u,1u}, {"min","646",239u,1u}, {"ming","6464",114u,1u},
    {"miu","648",399u,1u}, {"mo","66",164u,1u}, {"mou","668",309u,1u}, {"mu","68",148u,1u},
    {"na","62",48u,1u}, {"nai","624",290u,1u}, {"nan","626",135u,1u}, {"nang","6264",387u,1u},
    {"nao","626",282u,1u}, {"ne","63",157u,1u}, {"nei","634",196u,1u}, {"nen","636",388u,1u},
    {"neng","6364",75u,1u}, {"ng","64",415u,1u}, {"ni","64",13u,1u}, {"nian","6426",93u,1u},
    {"niang","64264",347u,1u}, {"niao","6426",353u,1u}, {"nie","643",379u,1u}, {"nin","646",307u,1u},
    {"ning","6464",339u,1u}, {"niu","648",296u,1u}, {"nong","6664",306u,1u}, {"nou","668",403u,1u},
    {"nu","68",329u,1u}, {"nuan","6826",360u,1u}, {"nun","686",412u,1u}, {"nuo","686",352u,1u},
    {"nv","68",175u,1u}, {"nve","683",386u,1u}, {"o","6",257u,0u}, {"ou","68",303u,0u},
    {"pa","72",271u,1u}, {"pai","724",201u,1u}, {"pan","726",280u,1u}, {"pang","7264",318u,1u},
    {"pao","726",277u,1u}, {"pei","734",240u,1u}, {"pen","736",370u,1u}, {"peng","7364",242u,1u},
    {"pi","74",251u,1u}, {"pian","7426",162u,1u}, {"piao","7426",285u,1u}, {"pie","743",396u,1u},
    {"pin","746",178u,1u}, {"ping","7464",151u,1u}, {"po","76",269u,1u}, {"pou","768",392u,1u},
    {"pu","78",259u,1u}, {"qi","74",20u,1u}, {"qia","742",373u,1u}, {"qian","7426",95u,1u},
    {"qiang","74264",223u,1u}, {"qiao","7426",292u,1u}, {"qie","743",168u,1u}, {"qin","746",250u,1u},
    {"qing","7464",72u,1u}, {"qiong","74664",369u,1u}, {"qiu","748",167u,1u}, {"qu","78",62u,1u},
    {"quan","7826",136u,1u}, {"que","783",193u,1u}, {"qun","786",313u,1u}, {"ran","726",101u,1u},
    {"rang","7264",200u,1u}, {"rao","726",359u,1u}, {"re","73",278u,1u}, {"ren","736",14u,1u},
    {"reng","7364",346u,1u}, {"ri","74",182u,1u}, {"rong","7664",218u,1u}, {"rou","768",289u,1u},
    {"ru","78",56u,1u}, {"rua","782",410u,1u}, {"ruan","7826",324u,1u}, {"rui","784",356u,1u},
    {"run","786",372u,1u}, {"ruo","786",316u,1u}, {"sa","72",336u,1u}, {"sai","724",279u,1u},
    {"san","726",176u,1u}, {"sang","7264",367u,1u}, {"sao","726",363u,1u}, {"se","73",233u,1u},
    {"sen","736",361u,1u}, {"seng","7364",391u,1u}, {"sha","742",213u,2u}, {"shai","7424",376u,2u},
    {"shan","7426",222u,2u}, {"shang","74264",43u,2u}, {"shao","7426",163u,2u}, {"she","743",154u,2u},
    {"shei","7434",335u,2u}, {"shen","7436",42u,2u}, {"sheng","74364",61u,2u}, {"shi","744",0u,2u},
    {"shou","7468",90u,2u}, {"shu","748",80u,2u}, {"shua","7482",337u,2u}, {"shuai","74824",314u,2u},
    {"shuan","74826",395u,2u}, {"shuang","748264",288u,2u}, {"shui","7484",152u,2u}, {"shun","7486",322u,2u},
    {"shuo","7486",71u,2u}, {"si","74",88u,1u}, {"song","7664",268u,1u}, {"sou","768",350u,1u},
    {"su","78",173u,1u}, {"suan","7826",227u,1u}, {"sui","784",179u,1u}, {"sun","786",331u,1u},
    {"suo","786",111u,1u}, {"ta","82",39u,1u}, {"tai","824",124u,1u}, {"tan","826",252u,1u},
    {"tang","8264",267u,1u}, {"tao","826",246u,1u}, {"te","83",212u,1u}, {"tei","834",404u,1u},
    {"teng","8364",325u,1u}, {"ti","84",70u,1u}, {"tian","8426",96u,1u}, {"tiao","8426",226u,1u},
    {"tie","843",287u,1u}, {"ting","8464",183u,1u}, {"tong","8664",87u,1u}, {"tou","868",160u,1u},
    {"tu","88",170u,1u}, {"tuan","8826",308u,1u}, {"tui","884",234u,1u}, {"tun","886",380u,1u},
    {"tuo","886",281u,1u}, {"wa","92",294u,1u}, {"wai","924",174u,1u}, {"wan","926",108u,1u},
    {"wang","9264",118u,1u}, {"wei","934",11u,1u}, {"wen","936",84u,1u}, {"weng","9364",390u,1u},
    {"wo","96",6u,1u}, {"wu","98",54u,1u}, {"xi","94",29u,1u}, {"xia","942",83u,1u},
    {"xian","9426",33u,1u}, {"xiang","94264",28u,1u}, {"xiao","9426",49u,1u}, {"xie","943",73u,1u},
    {"xin","946",59u,1u}, {"xing","9464",44u,1u}, {"xiong","94664",286u,1u}, {"xiu","948",245u,1u},
    {"xu","98",123u,1u}, {"xuan","9826",206u,1u}, {"xue","983",100u,1u}, {"xun","986",253u,1u},
    {"ya","92",155u,1u}, {"yan","926",91u,1u}, {"yang","9264",92u,1u}, {"yao","926",37u,1u},
    {"ye","93",25u,1u}, {"yi","94",2u,1u}, {"yin","946",77u,1u}, {"ying","9464",82u,1u},
    {"yo","96",364u,1u}, {"yong","9664",94u,1u}, {"you","968",4u,1u}, {"yu","98",31u,1u},
    {"yuan","9826",67u,1u}, {"yue","983",126u,1u}, {"yun","986",216u,1u}, {"za","92",312u,1u},
    {"zai","924",12u,1u}, {"zan","926",301u,1u}, {"zang","9264",354u,1u}, {"zao","926",186u,1u},
    {"ze","93",199u,1u}, {"zei","934",384u,1u}, {"zen","936",169u,1u}, {"zeng","9364",302u,1u},
    {"zha","942",320u,2u}, {"zhai","9424",342u,2u}, {"zhan","9426",149u,2u}, {"zhang","94264",145u,2u},
    {"zhao","9426",161u,2u}, {"zhe","943",9u,2u}, {"zhei","9434",406u,2u}, {"zhen","9436",115u,2u},
    {"zheng","94364",99u,2u}, {"zhi","944",7u,2u}, {"zhong","94664",18u,2u}, {"zhou","9468",195u,2u},
    {"zhu","948",81u,2u}, {"zhua","9482",345u,2u}, {"zhuai","94824",398u,2u}, {"zhuan","94826",190u,2u},
    {"zhuang","948264",215u,2u}, {"zhui","9484",326u,2u}, {"zhun","9486",272u,2u}, {"zhuo","9486",323u,2u},
    {"zi","94",24u,1u}, {"zong","9664",211u,1u}, {"zou","968",237u,1u}, {"zu","98",188u,1u},
    {"zuan","9826",385u,1u}, {"zui","984",120u,1u}, {"zun","986",358u,1u}, {"zuo","986",58u,1u},
};

inline constexpr size_t kMandarinSyllableCount =
    sizeof(kMandarinSyllables) / sizeof(kMandarinSyllables[0]);

// -----------------------------------------------------------------------------
// Canonical Toneless LSHK Jyutping 672-syllable table (sorted lexicographically).
// Extracted directly from songyan-pinyin/schema/dicts/songyan_jyutping_chars.dict.yaml.
// -----------------------------------------------------------------------------

struct JyutpingSyllableSpec {
  const char* spelling;
  uint16_t common_rank;  // 1 = highest corpus frequency in songyan_jyutping.
};

inline constexpr JyutpingSyllableSpec kJyutpingSyllables[] = {
    {"aa", 225}, {"aai", 404}, {"aak", 472}, {"aan", 519}, {"aang", 606}, {"aap", 540}, {"aat", 334}, {"aau", 532},
    {"ai", 496}, {"ak", 439}, {"am", 407}, {"an", 639}, {"ang", 589}, {"ap", 605}, {"at", 630}, {"au", 393},
    {"baa", 188}, {"baai", 340}, {"baak", 197}, {"baan", 140}, {"baang", 554}, {"baat", 456}, {"baau", 247}, {"bai", 282},
    {"bak", 376}, {"bam", 586}, {"ban", 149}, {"bang", 453}, {"bap", 670}, {"bat", 36}, {"bau", 610}, {"be", 557},
    {"bei", 48}, {"beng", 343}, {"bi", 460}, {"bik", 351}, {"bin", 75}, {"bing", 260}, {"bit", 232}, {"biu", 138},
    {"bo", 227}, {"bok", 266}, {"bong", 262}, {"bou", 19}, {"bui", 246}, {"buk", 429}, {"bun", 99}, {"bung", 573},
    {"but", 416}, {"caa", 190}, {"caai", 361}, {"caak", 265}, {"caam", 291}, {"caan", 176}, {"caang", 450}, {"caap", 553},
    {"caat", 368}, {"caau", 360}, {"cai", 381}, {"cak", 584}, {"cam", 278}, {"can", 234}, {"cang", 349}, {"cap", 421},
    {"cat", 495}, {"cau", 230}, {"ce", 161}, {"cek", 464}, {"ceng", 479}, {"ceoi", 67}, {"ceon", 277}, {"ceot", 87},
    {"ci", 20}, {"cik", 423}, {"cim", 293}, {"cin", 79}, {"cing", 30}, {"cip", 570}, {"cit", 237}, {"ciu", 202},
    {"co", 166}, {"coek", 365}, {"coeng", 59}, {"coi", 101}, {"cok", 616}, {"cong", 215}, {"cou", 223}, {"cuk", 242},
    {"cung", 92}, {"cyu", 216}, {"cyun", 63}, {"cyut", 559}, {"daa", 185}, {"daai", 38}, {"daam", 288}, {"daan", 111},
    {"daap", 274}, {"daat", 308}, {"dai", 76}, {"dak", 54}, {"dam", 534}, {"dan", 544}, {"dang", 244}, {"dap", 636},
    {"dat", 413}, {"dau", 273}, {"de", 562}, {"dei", 98}, {"dek", 566}, {"deng", 488}, {"deoi", 137}, {"deon", 347},
    {"deot", 603}, {"di", 264}, {"dik", 229}, {"dim", 95}, {"din", 143}, {"ding", 110}, {"dip", 433}, {"dit", 384},
    {"diu", 272}, {"do", 124}, {"doe", 613}, {"doek", 489}, {"doeng", 660}, {"doi", 184}, {"dok", 520}, {"dong", 145},
    {"dou", 8}, {"duk", 211}, {"dun", 649}, {"dung", 55}, {"dyun", 243}, {"dyut", 491}, {"e", 595}, {"eot", 651},
    {"faa", 164}, {"faai", 276}, {"faan", 44}, {"faat", 50}, {"fai", 220}, {"fan", 32}, {"fang", 631}, {"fat", 231},
    {"fau", 319}, {"fe", 533}, {"fei", 224}, {"fik", 652}, {"fit", 644}, {"fiu", 612}, {"fo", 118}, {"fok", 499},
    {"fong", 35}, {"fu", 27}, {"fui", 364}, {"fuk", 122}, {"fun", 292}, {"fung", 153}, {"fut", 587}, {"gaa", 18},
    {"gaai", 78}, {"gaak", 222}, {"gaam", 271}, {"gaan", 148}, {"gaang", 564}, {"gaap", 367}, {"gaat", 504}, {"gaau", 83},
    {"gai", 175}, {"gak", 629}, {"gam", 40}, {"gan", 121}, {"gang", 314}, {"gap", 406}, {"gat", 420}, {"gau", 72},
    {"ge", 542}, {"gei", 23}, {"geng", 445}, {"geoi", 97}, {"gi", 602}, {"gik", 221}, {"gim", 345}, {"gin", 77},
    {"ging", 53}, {"gip", 485}, {"git", 249}, {"giu", 296}, {"go", 66}, {"goe", 600}, {"goek", 572}, {"goeng", 409},
    {"goi", 210}, {"gok", 203}, {"gon", 418}, {"gong", 107}, {"got", 549}, {"gou", 114}, {"gu", 91}, {"gui", 518},
    {"guk", 284}, {"gun", 109}, {"gung", 21}, {"gut", 624}, {"gwaa", 335}, {"gwaai", 328}, {"gwaak", 615}, {"gwaan", 239},
    {"gwaang", 604}, {"gwaat", 565}, {"gwai", 123}, {"gwan", 172}, {"gwang", 509}, {"gwat", 346}, {"gwe", 655}, {"gwi", 668},
    {"gwik", 513}, {"gwing", 468}, {"gwit", 654}, {"gwo", 105}, {"gwok", 134}, {"gwong", 195}, {"gyun", 405}, {"haa", 61},
    {"haai", 261}, {"haak", 280}, {"haam", 344}, {"haan", 294}, {"haang", 398}, {"haap", 438}, {"haau", 141}, {"hai", 81},
    {"hak", 208}, {"ham", 248}, {"han", 375}, {"hang", 102}, {"hap", 159}, {"hat", 412}, {"hau", 46}, {"he", 623},
    {"hei", 25}, {"hek", 576}, {"heng", 498}, {"heoi", 173}, {"hik", 618}, {"him", 373}, {"hin", 241}, {"hing", 268},
    {"hip", 317}, {"hit", 551}, {"hiu", 427}, {"hm", 625}, {"hng", 574}, {"ho", 112}, {"hoe", 597}, {"hoeng", 167},
    {"hoi", 62}, {"hok", 119}, {"hon", 348}, {"hong", 196}, {"hot", 543}, {"hou", 22}, {"huk", 465}, {"hung", 93},
    {"hyun", 298}, {"hyut", 458}, {"jaa", 478}, {"jaai", 648}, {"jaak", 626}, {"jaang", 638}, {"jaap", 647}, {"jaau", 650},
    {"jai", 515}, {"jam", 108}, {"jan", 6}, {"jap", 182}, {"jat", 11}, {"jau", 5}, {"je", 132}, {"jeng", 548},
    {"jeoi", 449}, {"jeon", 535}, {"ji", 3}, {"jik", 135}, {"jim", 128}, {"jin", 17}, {"jing", 14}, {"jip", 156},
    {"jit", 303}, {"jiu", 96}, {"jo", 531}, {"joek", 171}, {"joeng", 68}, {"ju", 666}, {"juk", 157}, {"jung", 58},
    {"jyu", 7}, {"jyun", 9}, {"jyut", 130}, {"kaa", 527}, {"kaai", 568}, {"kaak", 583}, {"kaat", 481}, {"kaau", 475},
    {"kai", 392}, {"kak", 634}, {"kam", 378}, {"kan", 487}, {"kang", 599}, {"kap", 174}, {"kat", 550}, {"kau", 144},
    {"ke", 446}, {"kei", 41}, {"kek", 332}, {"keoi", 160}, {"keu", 653}, {"kik", 622}, {"kim", 536}, {"kin", 545},
    {"king", 339}, {"kip", 664}, {"kit", 385}, {"kiu", 402}, {"ko", 617}, {"koek", 563}, {"koeng", 275}, {"koi", 366},
    {"kok", 306}, {"kong", 386}, {"ku", 590}, {"kui", 408}, {"kuk", 443}, {"kung", 459}, {"kut", 474}, {"kwaa", 436},
    {"kwaai", 621}, {"kwaang", 493}, {"kwaat", 661}, {"kwai", 201}, {"kwan", 251}, {"kwang", 635}, {"kwik", 601}, {"kwok", 469},
    {"kwong", 437}, {"kyun", 506}, {"kyut", 399}, {"laa", 411}, {"laai", 389}, {"laak", 529}, {"laam", 297}, {"laan", 279},
    {"laang", 452}, {"laap", 269}, {"laat", 517}, {"laau", 594}, {"lai", 94}, {"lak", 503}, {"lam", 295}, {"lan", 642},
    {"lang", 611}, {"lap", 507}, {"lat", 593}, {"lau", 80}, {"le", 588}, {"lei", 28}, {"lek", 581}, {"leng", 397},
    {"leoi", 106}, {"leon", 170}, {"leot", 300}, {"leu", 656}, {"li", 523}, {"lik", 126}, {"lim", 394}, {"lin", 236},
    {"ling", 115}, {"lip", 522}, {"lit", 353}, {"liu", 158}, {"lo", 263}, {"loe", 646}, {"loek", 442}, {"loeng", 133},
    {"loi", 169}, {"lok", 200}, {"long", 305}, {"lou", 31}, {"luk", 187}, {"lung", 255}, {"lyun", 199}, {"lyut", 492},
    {"m", 29}, {"maa", 146}, {"maai", 198}, {"maak", 558}, {"maan", 154}, {"maang", 471}, {"maat", 571}, {"maau", 318},
    {"mai", 240}, {"mak", 287}, {"man", 43}, {"mang", 426}, {"mat", 86}, {"mau", 307}, {"me", 508}, {"mei", 64},
    {"meng", 410}, {"mi", 578}, {"mik", 511}, {"min", 65}, {"ming", 88}, {"mit", 486}, {"miu", 302}, {"mo", 219},
    {"mok", 329}, {"mong", 147}, {"mou", 13}, {"mui", 213}, {"muk", 252}, {"mun", 178}, {"mung", 336}, {"mut", 285},
    {"naa", 258}, {"naai", 355}, {"naam", 163}, {"naan", 311}, {"naap", 432}, {"naat", 556}, {"naau", 425}, {"nai", 512},
    {"nak", 667}, {"nam", 356}, {"nan", 608}, {"nang", 254}, {"nap", 525}, {"nat", 609}, {"nau", 379}, {"ne", 530},
    {"nei", 168}, {"neng", 657}, {"neoi", 204}, {"neot", 592}, {"ng", 206}, {"ngaa", 362}, {"ngaai", 400}, {"ngaak", 414},
    {"ngaam", 316}, {"ngaan", 270}, {"ngaang", 497}, {"ngaap", 669}, {"ngaat", 628}, {"ngaau", 514}, {"ngai", 245}, {"ngak", 627},
    {"ngam", 614}, {"ngan", 428}, {"ngang", 672}, {"ngap", 569}, {"ngat", 494}, {"ngau", 289}, {"ngit", 607}, {"ngo", 217},
    {"ngoi", 151}, {"ngok", 387}, {"ngon", 585}, {"ngong", 526}, {"ngou", 371}, {"ngung", 645}, {"ni", 352}, {"nik", 501},
    {"nim", 357}, {"nin", 180}, {"ning", 310}, {"nip", 461}, {"nit", 619}, {"niu", 454}, {"no", 476}, {"noek", 632},
    {"noeng", 434}, {"noi", 189}, {"nok", 538}, {"nong", 521}, {"nou", 286}, {"nuk", 582}, {"nung", 382}, {"nyun", 547},
    {"o", 431}, {"oi", 250}, {"ok", 448}, {"on", 165}, {"ong", 577}, {"ou", 372}, {"paa", 354}, {"paai", 235},
    {"paak", 370}, {"paan", 528}, {"paang", 401}, {"paat", 633}, {"paau", 313}, {"pai", 419}, {"pan", 333}, {"pang", 388},
    {"pat", 546}, {"pau", 579}, {"pe", 640}, {"pei", 228}, {"pek", 598}, {"peng", 637}, {"pik", 466}, {"pin", 177},
    {"ping", 117}, {"pit", 537}, {"piu", 324}, {"po", 320}, {"pok", 483}, {"pong", 380}, {"pou", 214}, {"pui", 209},
    {"puk", 575}, {"pun", 290}, {"pung", 451}, {"put", 555}, {"saa", 322}, {"saai", 359}, {"saak", 524}, {"saam", 338},
    {"saan", 194}, {"saang", 299}, {"saap", 463}, {"saat", 326}, {"saau", 440}, {"sai", 39}, {"sak", 552}, {"sam", 57},
    {"san", 33}, {"sang", 127}, {"sap", 447}, {"sat", 74}, {"sau", 10}, {"se", 131}, {"sei", 256}, {"sek", 383},
    {"seng", 444}, {"seoi", 49}, {"seon", 103}, {"seot", 226}, {"si", 2}, {"sik", 24}, {"sim", 415}, {"sin", 71},
    {"sing", 15}, {"sip", 391}, {"sit", 390}, {"siu", 34}, {"so", 162}, {"soe", 643}, {"soek", 502}, {"soeng", 4},
    {"soi", 567}, {"sok", 490}, {"song", 457}, {"sou", 90}, {"suk", 179}, {"sung", 321}, {"syu", 142}, {"syun", 85},
    {"syut", 477}, {"taa", 323}, {"taai", 192}, {"taam", 301}, {"taan", 283}, {"taap", 482}, {"taat", 510}, {"tai", 16},
    {"tam", 561}, {"tan", 441}, {"tang", 455}, {"tap", 641}, {"tau", 70}, {"tek", 539}, {"teng", 327}, {"teoi", 267},
    {"teon", 505}, {"teot", 620}, {"ti", 662}, {"tik", 470}, {"tim", 435}, {"tin", 120}, {"ting", 233}, {"tip", 516},
    {"tit", 417}, {"tiu", 191}, {"to", 325}, {"toi", 403}, {"tok", 396}, {"tong", 193}, {"tou", 60}, {"tuk", 596},
    {"tung", 47}, {"tyun", 337}, {"tyut", 580}, {"uk", 358}, {"ung", 591}, {"waa", 113}, {"waai", 363}, {"waak", 309},
    {"waan", 152}, {"waang", 560}, {"waat", 480}, {"wai", 37}, {"wak", 663}, {"wan", 84}, {"wang", 473}, {"wat", 395},
    {"we", 658}, {"wen", 665}, {"wet", 659}, {"wik", 462}, {"wing", 331}, {"wit", 671}, {"wo", 304}, {"wok", 341},
    {"wong", 129}, {"wu", 136}, {"wui", 69}, {"wun", 218}, {"wut", 369}, {"zaa", 253}, {"zaai", 424}, {"zaak", 259},
    {"zaam", 342}, {"zaan", 350}, {"zaang", 541}, {"zaap", 205}, {"zaat", 467}, {"zaau", 312}, {"zai", 82}, {"zak", 377},
    {"zam", 330}, {"zan", 139}, {"zang", 212}, {"zap", 422}, {"zat", 238}, {"zau", 52}, {"ze", 73}, {"zek", 484},
    {"zeng", 430}, {"zeoi", 116}, {"zeon", 89}, {"zeot", 500}, {"zi", 1}, {"zik", 51}, {"zim", 315}, {"zin", 104},
    {"zing", 26}, {"zip", 281}, {"zit", 186}, {"ziu", 155}, {"zo", 100}, {"zoek", 257}, {"zoeng", 45}, {"zoi", 207},
    {"zok", 183}, {"zong", 181}, {"zou", 56}, {"zuk", 125}, {"zung", 12}, {"zyu", 42}, {"zyun", 150}, {"zyut", 374},
};

inline constexpr size_t kJyutpingSyllableCount =
    sizeof(kJyutpingSyllables) / sizeof(kJyutpingSyllables[0]);

// -----------------------------------------------------------------------------
// Fast syllable lookup & formatting helpers.
// -----------------------------------------------------------------------------

inline std::string_view SyllableSpelling(InputMode mode, uint16_t id) {
  if (IsJyutpingMode(mode)) {
    return (id < kJyutpingSyllableCount) ? std::string_view(kJyutpingSyllables[id].spelling)
                                         : std::string_view{};
  }
  return (id < kMandarinSyllableCount) ? std::string_view(kMandarinSyllables[id].spelling)
                                       : std::string_view{};
}

inline uint16_t SyllableCommonRank(InputMode mode, uint16_t id) {
  if (IsJyutpingMode(mode)) {
    return (id < kJyutpingSyllableCount) ? kJyutpingSyllables[id].common_rank : 9999u;
  }
  return (id < kMandarinSyllableCount) ? kMandarinSyllables[id].common_rank : 9999u;
}

inline uint16_t LookupMandarinId(std::string_view spelling) {
  size_t lo = 0;
  size_t hi = kMandarinSyllableCount;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const int cmp = std::string_view(kMandarinSyllables[mid].spelling).compare(spelling);
    if (cmp == 0) return static_cast<uint16_t>(mid);
    if (cmp < 0) lo = mid + 1;
    else hi = mid;
  }
  return kInvalidSyllableId;
}

inline uint16_t LookupJyutpingId(std::string_view spelling) {
  size_t lo = 0;
  size_t hi = kJyutpingSyllableCount;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const int cmp = std::string_view(kJyutpingSyllables[mid].spelling).compare(spelling);
    if (cmp == 0) return static_cast<uint16_t>(mid);
    if (cmp < 0) lo = mid + 1;
    else hi = mid;
  }
  return kInvalidSyllableId;
}

inline uint16_t LookupSyllableId(InputMode mode, std::string_view spelling) {
  if (IsJyutpingMode(mode)) return LookupJyutpingId(spelling);
  // Normalize common ü/v user variants (lue->lve, nue->nve, jv/qv/xv/yv->ju/qu/xu/yu).
  if (spelling == "lue") return LookupMandarinId("lve");
  if (spelling == "nue") return LookupMandarinId("nve");
  if (spelling.size() >= 2 &&
      (spelling[0] == 'j' || spelling[0] == 'q' || spelling[0] == 'x' || spelling[0] == 'y') &&
      spelling[1] == 'v') {
    std::string norm(spelling);
    norm[1] = 'u';
    return LookupMandarinId(norm);
  }
  return LookupMandarinId(spelling);
}

inline char LetterToT9Digit(char ch) {
  if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  switch (ch) {
    case 'a': case 'b': case 'c': return '2';
    case 'd': case 'e': case 'f': return '3';
    case 'g': case 'h': case 'i': return '4';
    case 'j': case 'k': case 'l': return '5';
    case 'm': case 'n': case 'o': return '6';
    case 'p': case 'q': case 'r': case 's': return '7';
    case 't': case 'u': case 'v': return '8';
    case 'w': case 'x': case 'y': case 'z': return '9';
    default: return '\0';
  }
}

inline std::string LettersToT9Digits(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (char c : text) {
    const char d = LetterToT9Digit(c);
    if (d != '\0') out.push_back(d);
  }
  return out;
}

inline bool IsT9Digit(char ch) { return ch >= '2' && ch <= '9'; }

// -----------------------------------------------------------------------------
// QWERTY spatial geometry (matches songyan_lm_typo.h).
// -----------------------------------------------------------------------------

struct QwertyKeyCenter {
  float row;
  float col;
};

struct QwertyNeighbor {
  char key;
  float dist;
};

inline constexpr float kQwertyNeighborMaxDist = 1.25f;
inline constexpr float kTouchOffsetClamp = 0.75f;

inline const std::array<QwertyKeyCenter, 26>& QwertyKeyCenters() {
  static const std::array<QwertyKeyCenter, 26> kCenters = []() {
    std::array<QwertyKeyCenter, 26> centers{};
    const char* rows[3] = {"qwertyuiop", "asdfghjkl", "zxcvbnm"};
    const float x_off[3] = {0.0f, 0.35f, 0.85f};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; rows[r][c] != '\0'; ++c) {
        centers[static_cast<size_t>(rows[r][c] - 'a')] = {
            static_cast<float>(r), static_cast<float>(c) + x_off[r]};
      }
    }
    return centers;
  }();
  return kCenters;
}

inline const std::vector<QwertyNeighbor>& GetQwertyNeighbors(char ch) {
  static const std::vector<QwertyNeighbor> kEmpty;
  static const std::array<std::vector<QwertyNeighbor>, 26> kTable = []() {
    std::array<std::vector<QwertyNeighbor>, 26> tbl;
    const auto& centers = QwertyKeyCenters();
    for (int a = 0; a < 26; ++a) {
      for (int b = 0; b < 26; ++b) {
        if (a == b) continue;
        const float dr = centers[a].row - centers[b].row;
        const float dc = centers[a].col - centers[b].col;
        const float d = std::hypot(dr, dc);
        if (d <= kQwertyNeighborMaxDist) {
          tbl[static_cast<size_t>(a)].push_back({static_cast<char>('a' + b), d});
        }
      }
      std::sort(tbl[static_cast<size_t>(a)].begin(), tbl[static_cast<size_t>(a)].end(),
                [](const QwertyNeighbor& x, const QwertyNeighbor& y) {
                  return x.dist != y.dist ? x.dist < y.dist : x.key < y.key;
                });
    }
    return tbl;
  }();
  if (ch < 'a' || ch > 'z') return kEmpty;
  return kTable[static_cast<size_t>(ch - 'a')];
}

inline float TouchAdjustedNeighborCost(char typed, char neighbor, float base_dist,
                                       float dx, float dy) {
  if (typed < 'a' || typed > 'z' || neighbor < 'a' || neighbor > 'z') {
    return base_dist * base_dist;
  }
  const auto& c = QwertyKeyCenters();
  const auto& k0 = c[static_cast<size_t>(typed - 'a')];
  const auto& k1 = c[static_cast<size_t>(neighbor - 'a')];
  const float tr = k0.row + std::clamp(dy, -kTouchOffsetClamp, kTouchOffsetClamp);
  const float tc = k0.col + std::clamp(dx, -kTouchOffsetClamp, kTouchOffsetClamp);
  const float d_nb_sq = (k1.row - tr) * (k1.row - tr) + (k1.col - tc) * (k1.col - tc);
  const float d_self_sq = dx * dx + dy * dy;
  return std::clamp(d_nb_sq - d_self_sq, 0.25f, 2.0f);
}

// -----------------------------------------------------------------------------
// All 6 Double Pinyin encoders (canonical Mandarin syllable -> 2-key code).
// -----------------------------------------------------------------------------

inline std::string EncodeDoublePinyin(std::string_view syl, DoublePinyinLayout layout,
                                      std::string* out_alt = nullptr) {
  if (out_alt) out_alt->clear();
  if (syl.empty()) return {};

  // Zero-initial syllables.
  if (syl == "a" || syl == "e" || syl == "o" || syl == "ai" || syl == "ei" ||
      syl == "ao" || syl == "ou" || syl == "an" || syl == "en" || syl == "er" ||
      syl == "ang" || syl == "eng") {
    if (layout == DoublePinyinLayout::kXiaohe || layout == DoublePinyinLayout::kZiranma) {
      if (syl.size() == 1) return std::string(2, syl[0]);
      if (syl.size() == 2) return std::string(syl);
      if (syl == "ang") return "ah";
      if (syl == "eng") return "eg";
      return {};
    }
    if (layout == DoublePinyinLayout::kMicrosoft || layout == DoublePinyinLayout::kSogou) {
      if (syl == "a") return "oa";
      if (syl == "o") return "oo";
      if (syl == "e") return "oe";
      if (syl == "ai") return "ol";
      if (syl == "ei") return "oz";
      if (syl == "ao") return "ok";
      if (syl == "ou") return "ob";
      if (syl == "an") return "oj";
      if (syl == "en") return "of";
      if (syl == "ang") return "oh";
      if (syl == "eng") return "og";
      if (syl == "er") return "or";
      return {};
    }
    if (layout == DoublePinyinLayout::kAbc) {
      if (syl == "a") return "oa";
      if (syl == "o") return "oo";
      if (syl == "e") return "oe";
      if (syl == "ai") return "ol";
      if (syl == "ei") return "oq";
      if (syl == "ao") return "ok";
      if (syl == "ou") return "ob";
      if (syl == "an") return "oj";
      if (syl == "en") return "of";
      if (syl == "ang") return "oh";
      if (syl == "eng") return "og";
      if (syl == "er") return "or";
      return {};
    }
    if (layout == DoublePinyinLayout::kZiguang) {
      if (syl == "a") return "oa";
      if (syl == "o") return "oo";
      if (syl == "e") return "oe";
      if (syl == "ai") return "op";
      if (syl == "ei") return "ok";
      if (syl == "ao") return "oq";
      if (syl == "ou") return "oz";
      if (syl == "an") return "or";
      if (syl == "en") return "ow";
      if (syl == "ang") return "os";
      if (syl == "eng") return "ot";
      if (syl == "er") return "oj";
      return {};
    }
  }

  // Initial mapping.
  char init = syl[0];
  size_t fin_pos = 1;
  if (syl.size() >= 2 && syl[1] == 'h') {
    if (syl[0] == 'z' || syl[0] == 'c' || syl[0] == 's') {
      fin_pos = 2;
      if (layout == DoublePinyinLayout::kAbc) {
        init = (syl[0] == 'z') ? 'a' : (syl[0] == 'c' ? 'e' : 'v');
      } else if (layout == DoublePinyinLayout::kZiguang) {
        init = (syl[0] == 'z') ? 'u' : (syl[0] == 'c' ? 'a' : 'i');
      } else {
        // Xiaohe, Ziranma, Microsoft, Sogou share zh=v, ch=i, sh=u.
        init = (syl[0] == 'z') ? 'v' : (syl[0] == 'c' ? 'i' : 'u');
      }
    }
  }
  const std::string_view fin = syl.substr(fin_pos);
  char f = '\0';

  switch (layout) {
    case DoublePinyinLayout::kXiaohe: {
      if (fin == "a" || fin == "o" || fin == "e" || fin == "i" || fin == "u" || fin == "v") f = fin[0];
      else if (fin == "iu") f = 'q';
      else if (fin == "ei") f = 'w';
      else if (fin == "uan") f = 'r';
      else if (fin == "ue" || fin == "ve") f = 't';
      else if (fin == "un") f = 'y';
      else if (fin == "uo") f = 'o';
      else if (fin == "ie") f = 'p';
      else if (fin == "ong" || fin == "iong") f = 's';
      else if (fin == "ing" || fin == "uai") f = 'k';
      else if (fin == "ai") f = 'd';
      else if (fin == "en") f = 'f';
      else if (fin == "eng") f = 'g';
      else if (fin == "iang" || fin == "uang") f = 'l';
      else if (fin == "ang") f = 'h';
      else if (fin == "ian") f = 'm';
      else if (fin == "an") f = 'j';
      else if (fin == "ou") f = 'z';
      else if (fin == "ia" || fin == "ua") f = 'x';
      else if (fin == "iao") f = 'n';
      else if (fin == "ao") f = 'c';
      else if (fin == "ui") f = 'v';
      else if (fin == "in") f = 'b';
      if (out_alt && (init == 'j' || init == 'q' || init == 'x' || init == 'y') && fin == "u") {
        *out_alt = std::string{init, 'v'};
      }
      break;
    }
    case DoublePinyinLayout::kZiranma: {
      if (fin == "a" || fin == "o" || fin == "e" || fin == "i" || fin == "u" || fin == "v") f = fin[0];
      else if (fin == "iu") f = 'q';
      else if (fin == "ia" || fin == "ua") f = 'w';
      else if (fin == "uan" || fin == "van") f = 'r';
      else if (fin == "ue" || fin == "ve") f = 't';
      else if (fin == "ing" || fin == "uai") f = 'y';
      else if (fin == "uo") f = 'o';
      else if (fin == "un" || fin == "vn") f = 'p';
      else if (fin == "ong" || fin == "iong") f = 's';
      else if (fin == "iang" || fin == "uang") f = 'd';
      else if (fin == "en") f = 'f';
      else if (fin == "eng") f = 'g';
      else if (fin == "ang") f = 'h';
      else if (fin == "ian") f = 'm';
      else if (fin == "an") f = 'j';
      else if (fin == "iao") f = 'c';
      else if (fin == "ao") f = 'k';
      else if (fin == "ai") f = 'l';
      else if (fin == "ei") f = 'z';
      else if (fin == "ie") f = 'x';
      else if (fin == "ui") f = 'v';
      else if (fin == "ou") f = 'b';
      else if (fin == "in") f = 'n';
      if (out_alt && (init == 'j' || init == 'q' || init == 'x' || init == 'y') && fin == "u") {
        *out_alt = std::string{init, 'v'};
      }
      break;
    }
    case DoublePinyinLayout::kMicrosoft:
    case DoublePinyinLayout::kSogou: {
      if (fin == "a" || fin == "o" || fin == "e" || fin == "i" || fin == "u") f = fin[0];
      else if (fin == "v" || fin == "uai") f = 'y';
      else if (fin == "iu") f = 'q';
      else if (fin == "ia" || fin == "ua") f = 'w';
      else if (fin == "uan") f = 'r';
      else if (fin == "ue") f = 't';
      else if (fin == "ve") {
        f = (layout == DoublePinyinLayout::kMicrosoft) ? 'v' : 't';
        if (out_alt) {
          *out_alt = std::string{init, (layout == DoublePinyinLayout::kMicrosoft) ? 't' : 'v'};
        }
      } else if (fin == "ui") f = 'v';
      else if (fin == "uo") f = 'o';
      else if (fin == "un") f = 'p';
      else if (fin == "ong" || fin == "iong") f = 's';
      else if (fin == "iang" || fin == "uang") f = 'd';
      else if (fin == "en") f = 'f';
      else if (fin == "eng") f = 'g';
      else if (fin == "ang") f = 'h';
      else if (fin == "ian") f = 'm';
      else if (fin == "an") f = 'j';
      else if (fin == "iao") f = 'c';
      else if (fin == "ao") f = 'k';
      else if (fin == "ai") f = 'l';
      else if (fin == "ing") f = ';';
      else if (fin == "ei") f = 'z';
      else if (fin == "ie") f = 'x';
      else if (fin == "ou") f = 'b';
      else if (fin == "in") f = 'n';
      break;
    }
    case DoublePinyinLayout::kAbc: {
      if (fin == "a" || fin == "o" || fin == "e" || fin == "i" || fin == "u" || fin == "v") f = fin[0];
      else if (fin == "ei") f = 'q';
      else if (fin == "ian") f = 'w';
      else if (fin == "iu") f = 'r';
      else if (fin == "iang" || fin == "uang") f = 't';
      else if (fin == "ing") f = 'y';
      else if (fin == "uo") f = 'o';
      else if (fin == "uan") f = 'p';
      else if (fin == "ong" || fin == "iong") f = 's';
      else if (fin == "ia" || fin == "ua") f = 'd';
      else if (fin == "en") f = 'f';
      else if (fin == "eng") f = 'g';
      else if (fin == "ang") f = 'h';
      else if (fin == "an") f = 'j';
      else if (fin == "ao") f = 'k';
      else if (fin == "ai") f = 'l';
      else if (fin == "iao") f = 'z';
      else if (fin == "ie") f = 'x';
      else if (fin == "in" || fin == "uai") f = 'c';
      else if (fin == "ou") f = 'b';
      else if (fin == "un") f = 'n';
      else if (fin == "ui" || fin == "ue" || fin == "ve") f = 'm';
      break;
    }
    case DoublePinyinLayout::kZiguang: {
      if (fin == "a" || fin == "o" || fin == "e" || fin == "i" || fin == "u" || fin == "v") f = fin[0];
      else if (fin == "ao") f = 'q';
      else if (fin == "en") f = 'w';
      else if (fin == "an") f = 'r';
      else if (fin == "eng") f = 't';
      else if (fin == "in" || fin == "uai") f = 'y';
      else if (fin == "uo") f = 'o';
      else if (fin == "ai") f = 'p';
      else if (fin == "ang") f = 's';
      else if (fin == "ie") f = 'd';
      else if (fin == "ian") f = 'f';
      else if (fin == "iang" || fin == "uang") f = 'g';
      else if (fin == "ong" || fin == "iong") f = 'h';
      else if (fin == "iu") f = 'j';
      else if (fin == "ei") f = 'k';
      else if (fin == "uan") f = 'l';
      else if (fin == "ou") f = 'z';
      else if (fin == "ia" || fin == "ua") f = 'x';
      else if (fin == "ing") f = 'c';
      else if (fin == "iao") f = 'b';
      else if (fin == "ue" || fin == "ve" || fin == "ui") f = 'n';
      else if (fin == "un") f = 'm';
      break;
    }
  }
  if (f == '\0') return {};
  return std::string{init, f};
}

}  // namespace songyan::ime

#endif  // SONGYAN_IME_SYLLABLES_H_
