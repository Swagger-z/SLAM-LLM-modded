class PinyinConfusionSet:
    def __init__(self):
        # 前后鼻音混淆
        self.nasal_pairs = {
            'an': ['ang'], 'ang': ['an'],
            'en': ['eng'], 'eng': ['en'],
            'in': ['ing'], 'ing': ['in'],
            'un': ['ong'], 'ong': ['un']
        }
        
        # 平翘舌音混淆
        self.retroflex_pairs = {
            'zh': ['z'], 'z': ['zh'],
            'ch': ['c'], 'c': ['ch'],
            'sh': ['s'], 's': ['sh']
        }
        
        # 声母混淆(包括嘴瓢)
        self.initial_pairs = {
            'l': ['n', 'r'],  # 老人->脑人
            'n': ['l', 'r'],  # 你->离
            'r': ['l', 'n'],  # 日->力
            'f': ['h'],       # 飞->黑
            'h': ['f'],       # 黑->飞
            'j': ['z', 'zh'], # 鸡->知
            'q': ['c', 'ch'], # 七->吃
            'x': ['s', 'sh'], # 西->师
            'b': ['p'],       # 爸->趴
            'p': ['b'],       # 跑->包
            'd': ['t'],       # 大->他
            't': ['d'],       # 他->大
            'g': ['k'],       # 哥->科
            'k': ['g']        # 科->哥
        }
        
        # 韵母混淆(双向)
        self.final_pairs = {
            'i': ['ei'],      # 西<->谢
            'ei': ['i'],      # 美<->米
            'ao': ['ou'],     # 跑<->剖
            'ou': ['ao'],     # 走<->找
            'an': ['ang', 'en'], # 班<->帮,本
            'en': ['an', 'eng'], # 分<->翻,风
            'in': ['ing', 'ian'], # 金<->精,间
            'ian': ['in', 'iang'], # 天<->听,张
            'iang': ['ian'],   # 张<->天
            'uan': ['uang'],   # 短<->装
            'uang': ['uan'],   # 装<->短
            'üan': ['üe'],     # 圆<->月
            'üe': ['üan'],     # 月<->圆
            'ong': ['eng'],    # 中<->争
            'eng': ['ong']     # 等<->动
        }
        
        # 整音节混淆(双向)
        self.syllable_pairs = {
            'chi': ['zi', 'ci'],   # 吃<->资,次
            'zi': ['chi'],         # 资<->吃
            'ci': ['chi'],         # 次<->吃
            'shi': ['si', 'xi'],   # 是<->四,西
            'si': ['shi'],         # 四<->是
            'xi': ['shi'],         # 西<->是
            'zhi': ['zi'],         # 知<->字
            'zi': ['zhi'],         # 字<->知
            'ri': ['li'],          # 日<->力
            'li': ['ri'],          # 力<->日
            'le': ['de'],          # 了<->的
            'de': ['le'],          # 的<->了
            'ne': ['le'],          # 呢<->了
            'le': ['ne'],          # 了<->呢
            'ge': ['de'],          # 个<->的
            'de': ['ge'],          # 的<->个
            'fou': ['hu'],         # 否<->乎
            'hu': ['fou'],         # 乎<->否
            'jiang': ['zhang'],    # 将<->张
            'zhang': ['jiang'],    # 张<->将
            'xiang': ['shang'],    # 想<->上
            'shang': ['xiang'],    # 上<->想
            'jin': ['jing'],       # 今<->经
            'jing': ['jin'],       # 经<->今
            'yin': ['ying'],       # 因<->应
            'ying': ['yin']        # 应<->因
        }
    def get_confusion_set(self, pinyin):
        """获取一个拼音的所有可能混淆音"""
        confused = set()
        
        # 1. 处理整音节混淆
        if pinyin in self.syllable_pairs:
            confused.update(self.syllable_pairs[pinyin])
        
        # 2. 处理声母混淆
        for initial, alternatives in self.initial_pairs.items():
            if pinyin.startswith(initial):
                rest = pinyin[len(initial):]
                for alt in alternatives:
                    confused.add(alt + rest)
        
        # 3. 处理韵母混淆
        for final, alternatives in self.final_pairs.items():
            if pinyin.endswith(final):
                # 获取声母部分
                for i in range(len(pinyin)-len(final), -1, -1):
                    initial = pinyin[:i]
                    for alt in alternatives:
                        confused.add(initial + alt)
        
        # 4. 处理前后鼻音
        for end, alternatives in self.nasal_pairs.items():
            if pinyin.endswith(end):
                base = pinyin[:-len(end)]
                for alt in alternatives:
                    confused.add(base + alt)
        
        # 5. 处理平翘舌音
        for initial, alternatives in self.retroflex_pairs.items():
            if pinyin.startswith(initial):
                rest = pinyin[len(initial):]
                for alt in alternatives:
                    confused.add(alt + rest)
                    
        return list(confused)