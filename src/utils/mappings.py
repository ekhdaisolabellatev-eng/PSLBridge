import json
from configs.config import SAVE_DIR

URDU_MAP={
    0:("S1","خوفزدہ","Afraid"),1:("S2","اجازت دینا","Allow"),
    2:("S3","غصہ","Angry"),3:("S4","تعریف کرنا","Appreciate"),
    4:("S5","پوچھنا","Ask"),5:("S6","خزاں","Autumn"),
    6:("S7","بچہ","Baby"),7:("S8","بینک","Bank"),
    8:("S9","کتاب","Book"),9:("S10","ٹوٹا ہوا","Broken"),
    10:("S11","بھائی","Brother"),11:("S12","پر سکون","Calm"),
    12:("S13","بچہ","Child"),13:("S14","بچے","Children"),
    14:("S15","چڑھنا","Climb"),15:("S16","بادل","Cloud"),
    16:("S17","سرد","Cold"),17:("S18","کنگھی","Comb"),
    18:("S19","آنا","Come"),19:("S20","مکمل","Complete"),
    20:("S21","کمپیوٹر","Computer"),21:("S22","روزانہ","Daily"),
    22:("S23","مشکل","Difficult"),23:("S24","طبیب","Doctor"),
    24:("S25","دروازہ","Door"),25:("S26","پینا","Drink"),
    26:("S27","جلدی","Early"),27:("S28","کھانا","Eat"),
    28:("S29","ناکام","Fail"),29:("S30","پنکھا","Fan"),
    30:("S31","والد","Father"),31:("S32","لڑنا","Fight"),
    32:("S33","مستقبل","Future"),33:("S34","خوش","Happy"),
    34:("S35","گھر","Home"),35:("S36","دستک","Knock"),
    36:("S37","اچھا","Nice"),37:("S38","رات","Night"),
    38:("S39","کھولنا","Open"),39:("S40","حکم","Order"),
    40:("S41","پاس کرنا","Pass"),41:("S42","پڑھنا","Read"),
    42:("S43","اداس","Sad"),43:("S44","کہنا","Say"),
    44:("S45","قینچی","Scissors"),45:("S46","دیکھنا","See"),
    46:("S47","سونا","Sleep"),47:("S48","مسکرانا","Smile"),
    48:("S49","کل","Tomorrow"),49:("S50","بند کرنا","Turn off"),
    50:("S51","چلانا","Turn on"),51:("S52","تم","You"),
}

def save_class_mapping(nc):
    mapping={str(i):{"sign_id":URDU_MAP[i][0],"urdu":URDU_MAP[i][1],
                     "english":URDU_MAP[i][2]} for i in range(nc) if i in URDU_MAP}
    with open(f"{SAVE_DIR}/class_mapping.json","w",encoding="utf-8") as f:
        json.dump(mapping,f,ensure_ascii=False,indent=2)
    print(f"class_mapping.json saved ({len(mapping)} entries)")