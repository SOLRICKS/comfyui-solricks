# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# Safety Checker

import base64
import hashlib
import logging
import re
import unicodedata
from types import MappingProxyType

__version__ = "0.1.0"
MAX_PROMPT_LENGTH = 10000
log = logging.getLogger("SafetyChecker")

# SHA-256 policy data stored in Base85 format.
# Encoding only, not encryption.
def _load_hashes(groups):
    result = {}
    for size, count, encoded in groups:
        raw = base64.b85decode(encoded)
        if len(raw) != count * 32:
            raise RuntimeError("Invalid Safety Checker policy data.")
        values = frozenset(raw[i:i + 32] for i in range(0, len(raw), 32))
        if len(values) != count:
            raise RuntimeError("Duplicate Safety Checker policy data.")
        result[size] = values
    return MappingProxyType(result)

WORD_HASHES = _load_hashes((
    (1, 359, (
        '08{h~J#$8oBpzvpheDSL*%}^V^G{*8>bOw<1a~7{0a?MV{tsC#M26=gjSmT|SU7M*E=l%nD%+&b8i?KV0cJzNrr@7ic#z(22Tzrm'
        'yT1?1dMTEAIlt?~HBO7z0j`_Z6tb3OlwT}yfrJ$?)K%Fal>S*en0&6uw5C0B0qI6=z9cH3L_Dj6EvXzDB(LKC8p&sFl|8hTEt=h)'
        '0?FUKc>$IvbthAsf6WENL2Fm{nG9`Joxk{$cQTI;0~&hhGY3j`kgKz|!Uk!Cdk2ux))yNP;`{Un=iUK+16<pF_Np3e0r|E5?lHwP'
        'b*ZN($=O<eWz=5Lvh{om17(eTXhi1t{KGSW_zB`|*s2BEH#IgY&j*U%LU$N01UhBEUK3V-Z{z#;<t3#lQNvbHzf*l?*@Fx+Ui){_'
        '1remMy%n7<roI?2vGDL7k$qK0v0}ia6N43p@4Jl?2D5oKtg~VuQHbX`Y)9N>KA%+1ITHi0WfyLkTbww#2FL0ulMd#=LfP%Eb*o7+'
        '`{Dxvz{r$x7O;kFi7w?D2{fA-Qu9JA8NMJ+IJ+}TF#2nd?}BXJ&_{AgddNr^2|KGv*7m|Jbz<B=DPMpK=@N-mfvepJLTU}kcOn|6'
        '3^cZ3aHw{#r^|W7;)hjO>mh~m9FXI4=b~B1q#U-K3~e20hXH&QSndSV0&0iKpgnGI!Y@E76mv1-aJ5)24W;TNr4U6OB&*<39cSFO'
        'iL;K~1oI0l;`zh9Wa60^4l;-=WfU~g2_<aFv=l<@Wp}nz$T0>japC2&Wcg~e4-J)`+YNfT9zJcMPYkqK{Om}|kcDy}LAhBpGyBJ5'
        '4`;H0xZ0?iOdpNFL{*ej<BC-frp%<E#(w-x5p;yG5Ljoh`i7lAam3Rd+WpoHHhvroya7|MqGzKH{hYfI5W#EOakWv`?H=u<HGD`c'
        '0Rw|rmr6foN22q$o?V^O6m<S@_lV8=XxQ8?|6evXlhq$q;3|%y9^54n0;zl56vW!`bz6IkRFc-B!%_h{>O>D+TQOaW-l0IPw$GKx'
        '7S7@*q7aqW-=*O<(`YDM(-=P!LjU%|OTV@|)ES%d7Sn%jmxvGL&E4VnKlT*J5<FUr*A`p|5CU2>YJ7W_7<qQ(C!^vAeGL?HUGh@w'
        'U%Ak90~T&lV#!PNbF0wN88-xLmpiYh&oygrBD(1V5BB#u&T^2+E2XR4Vrja68Q;1x$j<%8n>?XWKI8DZY{X9&l6erWJ7d)8tVoVq'
        '8pfE>6^{i%)IMKVL&t?oJu}v*#(Yj`5jI(#B3%Q|8uL<CQ4C{Y39}%GO%YDsO<<%qq2UxCS3H1pDrzN}8`Ji&ErNNm3`^PDDTk!L'
        'r1KjFL=bwPi(SzZO)W>c9GB<kC~`EOY7DPE?@p}#?Y4$&dcO@|Z?c&m9g^UU9j{+hm;w-2IS6;y;{Z!_i^V;JR-Hk~@%jHoLBM-('
        '9t>zAb8h#4wCAfwVpnei>p!Zh&e2=;I-BR*0vSBy9%p)|Yi=`dd;RPw<p|>U7RSIpHcc7}^#@ZjnQmJpAMB2cUV#pshFG)$sTQ-o'
        'j(6cqm-$TI3kCoyGi1(EAN{EXX(l}tU+(4+kD}g>3eItenyWv)HV26X2}0y%AfzGYTYp|5`dLr3N(8z|+r&@~Ob^@-@^88Y{S4$i'
        'Ajo1Uslv}fuiGsngQalRY&RDmGakC7Q1P9>q@5foB7oEiCx&{#UVZIkh#=n~iNVdf1<?Eo{z+b_JCt`iBOus_e2w`geO~HtUwJ3R'
        '=#jkJN8sHV12C#`WBjsiBXyPLU~jG{QT>_mV9$S;gFFwCf1Z~14guK$X|!$$BfgcA=iyJLdY&Rrv@!olnzkO^DaygTvO7AJGdXW&'
        'B#i0aDY-r_Gqv-6jyB|U1Te@U-AzIX10Zl{G%-?JB+QCdsU<F{1<&3?Xb|PoI60D5?j^5@5>#fRf84i6B>V4|(h*Q-{not%iIM3+'
        'd^?abaKhubaKvpB4VM?vC5N0k>j%68K2OKN)aot=$@mP0nv^IJX1x&#!_D}AC}S7YVJC`-Zr5rZc1lnaV@-22ftU3DA;vNfaMIR9'
        'DsZ2AYyCbnPilGrQnaYBph3RK;ELX|EgNjh#VEBNDykuKtL3>t5ACyPS~R%`l^zbYnt3Qt6Tg;^9f5nuD?3zk1T}c?7l!3LANOqi'
        '&skc$glEi*pkRf8m5(9OD`f?eGgZeB@jtXCiQvw%=LzHDO#fy_#p^lsYz7rmE2w$(ou$=h!{ZAMeS%!lJ%AU_48O+$$iz^qsnJ^7'
        'EKUos8-5Ax%-RZgFyvS_ykj=|-2f#m1<UX(Hhw)pEtb8yAX+Znb&kHu%61Q0P76aLk`I}g^JD@^)_R=4E*HxtegYMN@{UsGY4i3?'
        'NFX@*s04ddYRhaNmzv-!E;tr{>Co!SEJnuE;#|WHX+J<QB(u<FI|%^dQ-s@!E=Zfks-r#txRTg{tSoWaR$p+tRp*u{kZ95TH!eoR'
        'E{wpVq<49`;a3q-z8^Yf*#>RxwPAdeZeNpR&G-01E}c^A5yNR^ebz&sk>Ap({KpnM@c5{{81FpS<w^t_F1=KwUI;~WHq9wbcAZw6'
        'HB!9K=BzNMj?T==*TRc{FXt$mbc7Z*7fE^{hixX=@DOnYXiO==_O+JvS|Eo}Fp7%k97S&~NuNH@7V)|TWq9EJp%}=@VjY1Ftk>LM'
        'GOiPZNWpE83Ov0;k$y0X5Ia;k&1WORFtwm`09^9YGYufD;8ePons8cq6&d4AGPj+6=GaG*W_Z%~AnfM;GmCJ7hISFXyqX_-%Q-r>'
        'Ht)lNM{fxM{nPP}+@jfKG|uM#83R=yVOQEuBIbtl4V?=4ValQ=jHO8H&kai3HRgyYVYXma!Wn{f7re)~P>rcP{BmQg^odE>`C59^'
        'Hxsp!sPzHOk*W+!$rF+v<#rcOQkb4wqhk_qMijj}Hyl!RVuXqy8T9PMiVzJrU4SUI)mc;JDR+yKBj(*JH_<)ulx<+6i*CZwm8?#m'
        'WXsNo<2Bsc*XslGRNlfvIaKz2JG!hK1ZW_bt>a04N>hZ^AX}1WKLcg_-AUv8IiANF*g^gjxO?wwyG9$#)m%63g_q%LlzEmIGo!xZ'
        'I!|}1+53#_Fd0IOPs`BBooN85yM^uPnX0eTp6=$tI}&VL7R&M4H>RCX`BKLtp(@nYe%e~uH;79^dhrW1JIRoJ@DsBOZ{>01D=YY^'
        '8=a^vZD<))J<_Gfd-LJfK8b)eSCM)<J(0g4jO`^*MY<zo?a=_i{3z~^91U(-KX5sQfd-tGof^C>^s=eIE3(39!XNH-H4B(7%A5fl'
        'Kg-t0E452OlTQ*$JJGAin_`Vzarktf;W&~`4EM<SKhao?(&EEJt=>XjINSZJ&eZa$HMzICqa~&{1U*#nKhxIOOysh-0b}c)<qTWf'
        '<mb$oEqo-<<l5CKZTJN!Ks53U+W+-KWZFrTEWNS?7IEZZWW_V7R>ugtkeRycK@BjgK+N#0CqsCO`qj%^alr13HZsg0l1sM}I6iNl'
        'L2){DeGKp{JPCTd8h9WRC$IddFx%&SZPH3<D`N1yLWML$XKLmBdHDg``*VRi2M-Sh(lVJ9iCV}yN*%yVLo`lN^YZtMl2lIVkw}}+'
        'gTN*7z+*$^Q&XMHX`=_IMAa%1RB=+${>sHXR*rgvQX-M{=<;vvdX~>mljTK5MTiqj1=&D*bejIc+P~4P5(mNL1?l&$b<T{S>e_C<'
        'MclKvO$%}To<N)fM&W$QehVb-(1Wp69K8}xV&;4ZM{C@PI@7(lD0_deR$qaFvR~%Gigz86waEOKcoqa<NN$bp9B!xh_gnCDzRJ(|'
        '_<m<BfgEz#wjjV^fK_hxNjm2skN+f2MUIa5?F!f#aBWhc<L{knRj2}bc@c=RN)4=8LNp4AMCxnVsS4W*njN1ps)X4yt2%pFlbPQI'
        'N*93MJ=91NHS*9>pI6b>G|*VVb*!z@XBX9e&>dm^OMahge9&x0FnDln68o!0r!bW`k~P*u*RZn~S(WK!OZ&voRXBgbPybE;b+g+u'
        'ruA8v4sJc<I=tKvol}NjObEHUF6eTYq10o+LlH6&{aH<W{Q^!14LZ{|d)O#4OyN|Z1IE(B?n73-!jMn}W9UM2qEhTd28)m%pE*iw'
        'P49|cMvtqmal;(L?sCGr!Cmqfz*krrH?T~}#KI$1PVF^~hy^fBW&rd#nN1#sPc+~nQ$j6F8`!K9p?)~9Pa&s(Ru;x2%@z+PIANHw'
        'AUfHy&$r9u@Dn6PTu(;^QJ7!=cW>Rk9w!7tiKdvpCKYmOA@@YtwM*$C`?9&_Qa_;0D(8YB#MaN3W|_Gfj(_=+yWb$mN^o$~SbO-{'
        'Qfk2fsDP~|!S*n1?#F{0Yp1AU&FKZ5W6cvF#CwL*QgluRm|W8{Pg^3iu=6v+6maFzW(y%F@}YDXA2oaqQ!sy=3X&YVmui~=rAegG'
        '&ym69dVLXtUVpvwocWA%Q)nTlJnR{LnQ#fYR5E8y#r$z@YR7&^Y9jKq6mOoYR5HF0k#@3fw-A=GW`Y(@WJR^iFW8wPpvxZd9vmyr'
        'RDRp3xc1J>A@gO}fKlFY8=_n1FDf_%LFqNTOVnRHRwZ#9^ME>iseX~u0@|Ob$Sj$*@H98koU%DP^ILeMR{i7W|8;&U8QtzJ+LRFW'
        '_{ZPUErxtSQ4TYXdxz*lS!^K#7_S4B-xz5h3C)A!lQr9Y4M7Yvac&G(zMEh}S$;%Z#OVDp>Yq$CnxepY6?O6Clvm<FT%QmW)Biwm'
        'S&A9l7a6kt?|`C>_+6NJfcq}`ik7;Z{DwdH^VAx=S+PM_1mr`&H*CSIL{N;iflDV&-iBPoEV#6;4i-b6T9`3ZHD&~><cv1cvola_'
        'eErdcf)xvL^Ki|aU!&QyTHgp|qNj+#X_CY^<;bj+BXx}F!bVFGx7K*@&(A73TJOY_Y+DF=sixdbL@w+Eql;5&I=3ueoElSI<fBiV'
        'TR-oKnJ8;6C+uN{vi_=WRymWNB24QP+Q#A2I(si_Tl|)~(6fb_ck#z?B}V?noAdsGG)EyxD&@W@Bm9A#Tosi_d@wU>0et%XIN^Xn'
        'xEQH((DpMw2FvK&`@0eeU2vSzK)D50qaktB(vGcNgXI=YUdjAhxPY$64@^5sUJib)^@Jk?hVi6ad-muDak-3-C@XuvUSVlGE8bhk'
        'US{7w-DbXY=m3tEQa<vqZ4AWv*?{q5A!G8>W?_n}U)31fwV-OC*M-4bu&x9NXtCQ&`d6Q+v)3PE`j?_oU>Jd;s%v~DzdOJ!ephC;'
        '2rC>R6ZN?Cq<Z*C?MmdbU~l<ru%8E^<uAK>kl)Rr%{)BxY%^i~)@<4Q*Ekm8V8F=2E81&)TD!0X7(zG0x{dOl!g^Vy-<!prZaIS&'
        'V8`i#Azo)Jme``g9YRU3y?(*_WiNQD$BkS=R~muBVK>uAVZbo~{4p0Hin(peO+<?#mw7;mr#+_4(1rY1VxtTeir(l=tdVL&FV`p?'
        '@Ll@z-x~K0{VclwUBYvdV+L5Aa;_OlmeuH1IfMQO8tL0mw+X)M>Hb_klq7wmW3!~#{}Q}WhNR+F_SIE$p|wx-bXhKIc12_<gidVB'
        'WL_MZ4!<4hyoo-O-O(2yb}X}*ho2qbZ3O?yOBdDSWM|20mIHEJB;ON0WiMGa7R#5j=*1H{h7Q-WDybM+WsVa#Hb(_B4aNos^m$mP'
        'ZB~QV4a?8?yd-nA@-nTWW(vO%M-KTr*7%wNy*(d|K$!aF({gJ`eOj8}xJ{qgXFy#+WOBJ2p6Bn%0}V(>N19uj1eJ6I9L{2ACBC%T'
        'X+Z{@nRL#t(i*9_23|l{&NV<PrqcHHkaH6p@Yz>iYBZ4B#+0>!)Po$VOrQ4-wv6n2AdPzc-QawdkV^$GYEV@}7LIroPA96#rA!KI'
        '+;>I4%!lO=Mwd?x#&aeOYYW@D(x(z40}q^TENZfIB8W%XP|q9~zwZ+Q2}uW-Yd$F0^Q)d&g9s||Z3)>9^9nw>@qwY9QIimo=Q!U^'
        'YqnX#{JCi5`o^_dd(+L6f47Z>(@JKotX37KXK9=QYwwsfFo<X(#ClbU#xuZ+Gx}F8t9Ixs)LXmJJ|irGYxbvg3(?cd4vOdvsEws5'
        'O@hpW@?9xy_FCZ;VF3%PYzs@`&RfExR;0q}l%`{#MWs~mpoFd-F75tB6_gOUY!Mjf;3-+ETHvuzQh!l(vCgRC1kOc_!tIcDd|z`6'
        'Y@l%)QxLQ`Y)-V2R6f6(loC*h7|;F*{=&87+UfLgY@->TKah32x!z$9vta$GP3r^__}zxFAD?7GBy++xZAsm)NHv6?A~cJe*Y0$a'
        '8B2dhR)RoGNS3Y$-$6AUZNXK~NdRJof~1m+M<y0}Pq493d5ny{nZ~HH`h#gaZdL{+I9VJ%zMi-ps)*s*alkYU81hyJgfrW%6zOy*'
        'Zo%+oxS^*AX_p2zGmXoy+v5V08Qs^5PsP%pfHdMAZzZg+d_G1Udc)g73sfI}(QPF?bKShSjgC<|#e%SOZ;EUPvLS6roaYYPIybqU'
        'C{<BlKk%Vk9{oW!#S|GlaC7bLUStOoRe;tIg7+9!)w6A8n+M0{(SS6b$IKqsaTDW7eyB#Lp1FHx^gj_gP$pJWavYynj4F;cRVJ@J'
        'a_>m(Mj?o8qAX^^Jm=aD&}{WRNUEbE{xOm{b$h-qbG~l}e3y=?<z03dcbrguEszqL|4S=2t@v9K@$9qcbc;8iC<>CkagAl~Os}<T'
        'YAo6>0|xSq+$q+1sF7yhb?@cH_BcyZB`!!a#>Cye!yL`?I@dw&RgaBEBV>v(c5uZheNBBl&^XA-8+F8jG6(Nz2k!66x9ll1(ldyk'
        'cIa#=1+Jh=F};-Th~{c~d6M;rL<Iy+pkIHQzPiKdcxX9cU5FC|N{-OQ>Dy)j%h&oNZXuiz>9twdFAV>Xc&hFcC=^Yj(rA&_Vu#)3'
        '@ueWwlNV-UVt+Ipj`%z|c}*|JZ$=A_eJv#Me7>(}l_<Y;RIb;aXJC%=MjQv>d2m({@ZwY0vRlyD({Xo&l#sP9tI>H^QD}mQK{v&i'
        'dYt%F@C6#T>-WX}hN(cFG`7fUX&exXuK3@hMc&Kddb27COBDbC1?vPqWp0$+ST-EAfwcziRUw^>U2s%!dfgxT#k)heNF$mT0bfKM'
        '`7Pz~lG?ay+?UFHR#_|Gdm*=D7S_oji)vLnJd=u~-|4OxBBUkuQ$q)~`#DDrdnV{-E8fb}hb5caUrnJd{>wPv2RC#SJ=FL1CJuJ;'
        'e1XDGO*&DWNb+y)JT+jtm_$=I+QM_855lnT@8yHOeV54Q&cozH)9`u$2yW^Np8@L{KeJYtiXIZz!SlX<fs?IRYYays{SiUs%_BTE'
        '*mSJ4Fr)<(wGpb?F5q+vgUYLBKAYb}pc)3sNpIsTOi{-@9i9P*DM0%NeyFU9gX@;n%#X6wLxsmt`aYg;-Ly`+2FO+@fI!#_CykHK'
        'g)atjfwta%u451h>wAWJc%)n};>>>>6)nQP3^ol0g_&$PC^E^@<1?$T7>GT<eW?|5v<Lhj`seK0xc;8*g`}>%@!)B)T1n=qJ%L6R'
        'gcoCX5L8}sdx4us7}VB1hB!Lq>5z!W=-ErE-slry!O?i;%%*qVD<{AOBZNe$hIgt2tHBO^eyB6FWpu_nXw|-*J~Pa&np0vs2dlKe'
        'hUNT_As>C`Ds`xFw`r{FkyDS<NI7f{Ye>Q@TTam}h?70CRj_+@+$S|cn^Aan@Fac97hCxuQ`nrhk0*Lfh_(iU0ip;HvrYT`Q#qXO'
        'nIibaPSGkaEdMFgM=&jKiRALeZOPGZh2Ht-GR_@FJEe+mMYI^EpBAc+(84i?iU<zO+VNf3DFd+WvFxhVF{_Fg$1y(*;~SSDOiqpq'
        'ipteyiRgTUtFzm2DiLdmEFyy12plA$*Sg?%cYvtPi!h&%8JXM!TN=a8GD2k+&;u)3IH33@Yj?*ERjt&EjmiDCe0#0f-Sl*QzCxZ1'
        't3V88?qIc^@a0>Gcas>)jq=OyM%v7!@#I7{QQorPIpQO4;j~Qw<d4rDi10o{j*QrL?P!`eMqy}Pk$9Q6YH}oHLj?CQNK-?7Ssc(I'
        'k3z75FFrcoNkgEz(3?ZY9}6I;t4q_ygqUYUiUVU-kM$P05^oB0+Ga{!P)N{IafT}O62zlWLrzUTDtg`!kN<xtYlm5G6p5J4<ouv;'
        'S8OoKH)s|8kRKkhc&F^bkXo3=(wF4gP8GXH>|H3mpKW-iP*^H<M0~$2>upVnkrqEf!a{6~j$?OW^LW@J>sB<KpZybVOLS}kqh#&Z'
        'k|ohZj^P6YVm$TN%;!OMbZH~HCiv^<@+eb=n2@2ClU3AgPp#JR>Ci%48hxq8Y=hz_W<p9IY;5nqz=Xp9lYJJZtv6S_Zry}P|E5Ce'
        '5kF4X1bw_Vd|1rvLFlBxl$u)qAHJrBf%&el?+S6fu57082l3yoMixfcQOi5Lm2LD)7KOMuntZ;d{{cE;1**~Hb0R*mlrxWJ@Kb{R'
        'm6m;_i`nuAq*2Aw$Lf273F7Fun6CD5_`!o*w-#3!mZ#vM3a@X>`Xon7PN1&f;|t~XZsgY%iuzCHa3x+tmmma;M1<ma+C|gQMl7V{'
        '^GG8X0f~Sz#q{Vh?-`)ymnUd4>K0>He&yo<!L&)cYr+XlJ8Vx?_~h<mrH;%{mxAWolqVy=Cbmh_^-Ap11Nxlx9ansrGT+ZIPvUeM'
        'nr9?GgQGgEHoc1B7n64&g&zN~h{gcX1`}+-3oO3Gn;KIU&j<x&0Z$<1eg0)bFFiAUUayO3$wKQ`-kNIYoTX*=ZG+NPG~(er@Hg|t'
        ';U~=l-eL*9>=VsDdvL1!oT@QE%Q?@#LytyUUoeL143+UOM3L`tv3YR5lIn}!ov{x~oHtjys6TMP@(!jZUc?DaT2(3*Y27&ry>I3f'
        'p3kAC3h;Rv9lf+)#d+c_WAR43kBK7F0luFhENSyfp6lQpQBq&rKtZXyd9eApc;FTwUk!qQTW}=?+hn;~p95WTW&n+Vg6C`14f#}3'
        'VK|tQrnuKX71^reN9j>ypei5x`ZBWNg+*n4(~Yu`SA&uQV1q*2Vy0wRQFaefpzH1jSChn)$lpLy2F9nR7W2J_fbXvDhQ$N!lcT$>'
        'qEJQ6`G2dut*1K?^w-vC`c&OGz0X-~N}_SBomk42qIE&CQgvM$)g}UN@l>b_2`i}c4^0_`?a&HSmp>oFqK8ftQo?wkwsqXGCsCc&'
        '*{A&pIedW3_LPl)b_VW`qnuJ_Fa;5Am(VS^h#EU7!O7Sb0b5L5_n{+<p{{x9qyZhQjr};~|AmfLg~#QOEQWxFP0i2-di{2MmN|T+'
        'qzajiN2@Y@Y<?Ge57i$n`d$`<Qdro1sTw?ZV4r}Iq%@s_9<&2G8re^KUR;v1tuF+GT_Q%aWAoe03WqHlq=B>)($t5@<2z;iY1!%9'
        'SNNLYCc*4L&nCJ}W*oRerQ6uJ;d`Biro&Gg*(~vEm(iTk+@#TU%A~b_DQ&__rY)ihsBG^bBDc;v@5*bDt#zCG{-%pzx;z_CLdV#r'
        'rky*~H_x}O=5_U=FPHG0faWJ8{k7rR)d1nTCXf2?s3U3Jq)jG>V|Azsmp4jqv98k2y-sOhd9jd53MXpPs7-#gp<ROVsZ{g8y~S;{'
        'Zw?&!L;k$1L|+USPGV4Ws94ox$l&0G=juO|i+9nYibTl^S2;rt)+tl&u#cJAsYo3)5EofQ3b9;bdIt^)%wXlzEko(N^}k-yd#D1w'
        'smEG5RdJp;I+jo6l{7j7ORwR2Kqsb-z`5T#-#w^@s<NOhTm6iW;7FlCiIOL{+20f${wN^MukszC%?t>ht341W-5T_Hy%j!^O5=K8'
        'HRfK3T%Zl7`FlestNv=stFEX<n6A(br{ub^GGlY2cIcSve#EzObzA#w33{HztIa_E8zYJW+Yz1u#h*!_d(H&h97WUd2gHN67KASx'
        'tP-Dv!76+&6}WayE@GAuq7s~MJe)IzZUTbG$(yrTtRv+cRK=;wC$08LUyi#r1gwWGrnLCH6V>KC6>xJltd9geBBQQ1^Q?_iUnD;w'
        'RK6RYgzh8x-C5o`NYci3tpbMCC6TR^y=jY=SVwdVsL^5YB~mag!3aV(4l~m0tvtk5CZ{y<oEnaQ?KGe++j68Wf+x}`|4J?tT^rO>'
        'u9exy2s9L;m8ZaSm;~5XKpzNU*JgIqz~-#~Nx&z+uGF#b)!$eQr@$g1;53bv)N}M;V~N4L_}xFqZ6>6KuIH2g0C&n@iyg*`VMA$l'
        'MTKR5fq(dUJ<^ac3UzA9uTIWG)``F->zzH(ys2<qq`g)lf#R;!nd?sA^$n!MuiTrWgz5$8`f#FOZoV5&@oOHg+8F=0eiMdi{oUQk'
        'u`g3vKR|x-Yt``1B|~`%PW}GmsW0R77uK#-1=X9Sv41TK5SP$;q5TMtd&(=J7#&)_t-PZHLZk*yCiY1sw20}`-pg4=UAL)DucUGx'
        '>*)a@?}F&t*3B(?Uxmdww3Puk$A^5_c>#$>)obALAJ)!k2(OLGkqd_8%Qtb@w7~a>`_R&o7BWve8Ej+RSiU}y^v3UFgLJ%UtfHc?'
        'wFWuKgKowzE})!mY_+A%d&8bf@|xF_zVYj+8n3tbwXe)-ZS}Unvs8}HTqO1lTt_5@-Ox`scKwdk@GJ7QwgZ#QHV}^*BwOy&vOI%7'
        'z$yrVce&mG(Zm3RlTmm#wwuwShZfKqjF0Af@b)8|q9g%omTR-0`T#2v_uLQ(w*Abo1lkm4Xd3CuKiK>~^$Nsw8GoRNoqL+uN<eq2'
        'w}$O}TO1>)Vr!wN3pu!<l-vLNGT7^n;}vdo9M#$Tx5y)tMwc@Bwhd?hrNx@1eBXiF2H03w{gXf+-A9WWy5B6^;{J+krl*O>xv8ZT'
        '<eH~h&rTGc$+$`~2;2k8yUi%wSDWygjsvyx&-BEC-pksp(13aOK(Wl&)A7{tyiXrM?^~8v-*|5I{au`Jk*hPw12?$kfD#U5>&RLr'
        'zo9MxcP_zRF^GlGZgjKGF_i3{m|VjnfLbM0MgYxwzr@JLs?@>y`UP=23u!f)P|pw{iLmy*%%t|Re;&6Oz)L|`ybp*>(l!f?rW^h6'
        '5Vw<vd;HTT`<j>JL=yp>!26Nr!M~F&!2_fE-+y7_niAm4jdalNw|)Rw-^NXI!6KT-Z^YfHWOPDive|q<>gP@Irgi~lfou~fAKMHz'
        '!RJ7DBejhk_=On%zU5*CzMc6_ZD)Xj1yf2(TT@VN!!9=0EM-14IHGE82RM!?BS~Bet5|R_j;A?eI7rQM#F5?)+6xvp`mc7L^6*jr'
        'Kg0#{245&VsrIm=@U<&O#G9htZ^0W_tvkVcVn!yRzqjY7c_8=2jKw>Gi}+^%#Hu}Z#x1zM%}Lq3?bZ3YOFHoFx4;+(MD_EMI+d{#'
        '#Mgcezo=}crOClYA_r7u_}2VhA26h<6{T4@&E7_t#Wj5aYHWUKfgwbUh^Va$6Qt@Ko70e2L#5nR6_CN4#v6!dB9j(E*8qVe#J|D~'
        'LDULRy)W71K_f7jZ50F>#(lDMMQrfYG*}cJqu{VNmV|d3Uz#swP;>(547d%S$Cx|$3!{N2r_TkZ#x0AsybO9OT{R_iLFp~MBZI+^'
        '$bpIe=oR$cyj*3sj>wTrd*cv;a9sp`>CT+{NrDXl$!8{$guTluc@K`ROgM~yQ+5h9Z0Z6P3YCu`<jzFD%QwU}7nLKkn0>(ZQaF&H'
        'D0Z^~2B+Z^a97&D9j+^R%T*j;d6*uV7;U&OGBxNtv-5Z|ZIZOVQHK-P%jda~%npcp4up3{`Oz1EbINCsz6==Xq@6juiAA=j$$C_m'
        '%sfFA>|vl$HLLd(ddtiF*W*A#O}eLs(ku{qhia+&%sh|B{pb_hy`<1LYn|B{qH1gpS*;0&4iOsd0gj&>%~`?qnd^F{^sc}H&&&Hf'
        'ttt|#NYd}!n0Nyruq?Ug&dJSL%w)S0J(!^<js9mSHp?MKS=irWwXb{GV!4GP&llE8{!ibA7EZTZz4iYhd*ysW0iD<VwHUNw`+zCd'
        '&%5mG=!sugnR1{!M2a%snc0&c^!dh9LUwl*F-8>7&+&_zk{N5yBAI1uLY)W;8VD%XMCH3MVsj44SO*JK(2t>RCV$}#rQF`<E|p7;'
        'X66Qi07x7b?;hWwhMdz8(8+2q$bwc@Brjj0()NW=!`VIC_wvRg8L+v_CJCEo(DM>!3~oEMH;F#DZa5PGCknK-dK=wxXvAqe=3rap'
        '(iCjte1a~Da!-itFCr&v^jB0?e|I&Z!(_{tA$glu((4RE)9lh}l7E7vji~oWR`wez&Hli`bN;;nC2JY5)4=elxc9qcfp3hNjo?`c'
        'p`g9Ls-^nnr=PNNYg{a?)F!A?9p<ns;h<-Yfn2!yFjfs45!+>ft<bZ!<3JJ@)K=s+5}$-y?y4&fFrVpZcxT=mA|#s)$}%Os2$4x8'
        ')XdtIb$*k+EV?`l+%~zzA*q(>kGr(x5v}5ky36OH)i)wmAj$DjPNz0$tq3|p?hGvy^=wG#l{Emh`fQ=))jhn2cHW7nM)73*Y{YOf'
        'WW`O=RD%)c`PbY&dY#hK)r3!04=novGn~3yo)4Z}7U5no{L>e;O_pmx=kpgo)&zS`iXTUW^ts1U=4qF6`g|YFF{e!Kye#VrUbZK2'
        ')~2LtZKBN>Kc*>Ilf17R*QHkdNQSSm7}Xc1Ayu+})~LLeSvG&wyPfV0p+B}6qgU6y90nBRA!H%T;<WNo*HXgW4?Mj_^x))`7oh^S'
        '3spFpMi)Prl=xF%xv91a*P3p=hfy&l7)6rX0|8r)+m>t9OSe(f^L8v7%6bHj*U|?j2JX%<w>bsR$BX*$DFUA8j*Q39T1gpM>;eEK'
        '*qQ!nIDiTpj+ji}`bh2en-7l&MX5M2W%v_J<<lE~*!M#Ny~_D%@)i$q7P?(G?|4oQtx>_9bNc>IbIsg>+D4k=2gd_49vhG3jk0N<'
        'N20lFTwna~Hj%gpZbPFK+F!Z@JWLm}#*nUvkp#1-bh)A`p!dQp7Sz?Lc{%|4+iuK=gj)j!Ofni@b8j*Y-bkw%(D2*yKaGWHn@m-2'
        '+s8!qB?+pqzdMT)OEU|GFFh0CnOAt9$r~=u`NAfT+<qnR*H7%+&78#Z+QLX7R{;boaw~fvQmRQmf6g+~+{}Uggmf`zTi+tc+B>Q4'
        '1tRh%+bjyx9P?^1R%9zr-bz+g?cOJ!wx=B8d2zjxwO7#HY^j=Hm!fTrNUV3C-~BRdKBhJF{b(92a>W8&F&q$K`#Nk%?s}I&cm`0-'
        ';Nk_mV5Mw%Lh!(}@zm&!*g`q#>m1ox^E6kEZ-G~?;e%Dj<VAO|(x7Z*@}tar{+;`vLVfu2Qk~INa`)Lx;<82AI&8N}_R|Z$d5P~#'
        'L~;l0D5Q7}7+MzJ{<+5J<G8BKubPMjy&PcG7aRMxHROPxK!Z_A{l0MVQatMM<OS!Q5~Dq*vUOe0(=d}(h4%DPeE??PTHs=#(ZEe?'
        '<Unr<-#TGVuh1*)ls7ccdpT!|ZI>X>NGaVmBH$Qv<zp0KHY(JUeWqAm45;LguXmx=BF<ight3{FDZgo^<~uN$xK9sd&R^yE)RT}K'
        'p5`{3|8uo|NdWqZcp&Be=BJe7py#4vp~!K)&aA5_Pu(<OsJq=+hUCKT>&k|I=Y>LQ&Hb2pB@ub@qGFcHg!SHDZ!XQa0f&LXS>*nm'
        '=Zm06-o0E^c7GyuIN(u7budy<g|K@y_aw*|Y5ZS`=tFPL1;CE#8!9hwB`L|Zj?R@x-{##Pn*MHTv6NWa=>uscz<qM0C_$WQQ-m;R'
        'dP}v!^zgRF?~&A|s*%gh>Rdckg+z9<^pts;p;v3BoKaA3(uTIY1Dm$SEd5h$>k|=Y$pqSPgGG{KK6Aq-w=Ld*2Pc;l_(37sFub+2'
        '>t%6;t;@_yMb+*fi3`Ajbw#;WK0PHd5+_^3c|+8c?E3<Jvri@}WqxQ}TM~CJyGh#_!gZnM<JSK<(rGL}?JOFDR#iTa1<*sWk-8Oo'
        'gIdv4HOUDC82KT}82UrE?gJ|?M8v@W?Y{}Qd*Spu&=QOF{^#(2MSl!%?=_$!?zx7h2<_sisFtTB!ZE{G6!@?+If746M=Hh5Jv+Iq'
        '?%U)OH>93({KIfjr!D_0B!tjOXGm9UKTHPunhg8n?-wk}4qpq_?`+6a=4JhK75~tyCu`5%5|Sv|w8Xr(?>v0MT0`G}bVs$-gN;!|'
        'lW%KRNK~H~(Sy^QSu3?K@9qdIRAypOpBXNy^M}6b9c6}%#AmteMQ3F3TmVzP@Zh*S^^iO>6FJ!~4s}BqizRrrFVbY*DCqoA6(y+?'
        '@fLrpq_(2w0c9w7x?Z=am;I2iGfBt?7Bqa@qp8^;@orHt@{gH6E*LNBRp~RVSduNFPYZ83BRw__rv0TZ^0-CQ_|7Gl6#VxmM&#d4'
        'm2`>XcgDy6;7QnS90C^!^YB?U$g9#L7*%>CMf4Yg;*=|HVw9F19k*}jF*-^v^;t%LP$9ooTjPUZ*-a=!ry$$_o#QU^JCcT6q?)Cs'
        '^@V!>LNNv&Q)mS|-LH0+4_}@oN(#kKnIYyCc_Z}<_re;kl_MQIrDq<lwll{lt7`294z^a6BoP^-P5yTy`Gqb31n=oD8A|66$1MXA'
        'rM(1VjVaF9liWxYGOkYc{QKc;&AyMN=G?2J!E$TIr~Ci1Sh(8$qbL$LO^cqC{R-_OcS5dEy75Rt5$Nv*jok}3VcxHkpASDGcC)j$'
        '{dP*W9!GAd<c+!QxJtlH0>mInS#%T5ocZ31S>BYh{d<I6t_xt!O)E>epSArvc;S+9sV}$pY~rAP`D6u>{$yj$f8U+C4PQO*L{82U'
        ')sSfJ=9jVILR$v!!cu?P|BM`y)zoVw8r2ajPST@U-&qeBtZ5YcCtGXbndnx1'
    )),
    (2, 42, (
        '1d`C@gAF~TS4xFiT;Otfo;gwxK+Q+{&6i7dYg!X%1#^Tk*G1aFmnO`0BR`!Zq=YyYCAKMwx(P@$*of>}3ToiSt&ca%!MBhWDb(XN'
        '=H?b$InXHE9k%fd+^dx25eE|Cbm|^SqUahldR`nRhhS|s<5)wvG)YQT4+nUZ5<J}}m@ZDaD>N=$Ak9EIIJvUZr{dbrLCftcZz`+~'
        '6wSDcU0o%r8%Q5EA}y!04o{V&zmZG0gg*iK2i2s?Au1HOK_Z)DU#8YW5FeH)U<7b06$OReVdt-+8OO65BI$;_(uzT}-aB#KMP-fk'
        '55jp`es~KE<Fv+)AI4PHCi!Nz)mqm2taGM=hhxhShq4c+{JQ_AZ2sUs&n_c%H_*p~atdX#aQe*#kxD?+#AbViUG+2WZdu10KH)`~'
        'MGFBJ#$wo@T_q&;y2JNs@EUfH>+i6Ji&o~H`^s`xP$W-XoAR3KS$Zb$TbR=V@4?W$w<^~`6lQpy!EuE^P-gmdK0E$5Zv3nTjRLt0'
        'rNUtGe>~G2!PFOHk=3vAQrSIb3Fgus8)Xp)23wx1GLEKkgVtG~46kx6SAve4Q^7!lwWWmw7sv;6sD4bcMbHFg@sOLv&;l>K6;7bY'
        'Rzndl_=x*VQl0C0l=bq@@6MT0CbyMecabZ$O)-GbR)e6;US2X4)D}I{qPBfhoe}RXlkh0>HGXO_WryW-T$C(1w<_S+nOVI$tsN9{'
        'MzL3MTe;wisg<=tk})2BXFBaCRY5VbmW!g)Y@;^Jr%D+*QJ(n=y={nIq%J5?Y-zQSpyAfdra`AW^R!+A77-9Y_?%7~yU%ZtFI)DM'
        'Y=I$I$g-F9l8G`k9P%e9%m+K22D?4#g6yftvu7F8hDmE(C!Euxpf&JhYKX&`|Gt?WLvS@@rHjxHeLlyJl<=JM*PYh>+G`nLPdKYd'
        'E(ByC3UY0Ohq&UC7rDNLmB#siE}|;!(TDxr*sf(ZQuZch@i{j`kyLw>#VjnCmF`Pw&JKPzE~h<8F2^s(Mb7)T&Ns9@3%D6x<mg>;'
        'm~8*en6dMa%2uPUOCP~0p}S%A8>}-foFQsNy07|onZolZlwQdWhQq#_YdXoh)^Y#`#Yb(zdR9m6xwgi7or>(6OKfk*f1aX@jl28X'
        'ivg0uV%?b#;=SW-;k!Dos|P4K_}$-&?c>waZqBMCRclbvp-gR#{r3v0yd(|6v;1v@nxv?X*Mb#;g3(!tf^8BGtM>mJqO*&CxC_-O'
        'wa;k7G6z&|^_k1Vk`!ste_Ar_xEXF8{M?#VQIL=?wk@*ZbG`BlN|0v~dTgF#QwwKDIIiP?$?gCfd7P%Wz+u5U^x;38VTWFTh7q;o'
        'l^XUZ=zT4GW#x7&?lg&*!8BA8L8v?{(&;lnB^k=F&fZ{l=wm@1Pe)bp#e{rY#pu(ZX1rJ@FC#0AdPCpz2qc+snY7+s!(1xt=vcrU'
        '$p29E$UU74|M0?=8Sn~ezEFj0GkYnR`F+PI<dX;p$r4EI)gb)C6ii#sN9(e#S#1R5zw4Dw&f?R2uHu|P(%@=Tiq=(5YWf?Xwi5H+'
        '&K}>g3<W8iX!8K_sF7$S-sS0UUr%`FwsD5O7VWec=lOb=U$fYJI|0jibb%pi<p3W~97|Sse-BpoUr&v}_p(tq(h|9<WeBW@{xYPN'
        '<?Mrvj*dag4U9(VMpNOWg<aZjPIK6Qx&ze<;nh%V@G3Zfd2}1(nsf|{xXdDuwiEF%ak`Qz(P=!Pa5`y6'
    )),
    (3, 4, (
        'DHy%6ub9WpL^1Bva-jzAu$fTWLSxL#Jb-yLrpA{oo2O$mdPjM($E2~&Kam2%1fXl0vujpHyj)B*+C>rAxCNETc4PPNemu$2f}%(i'
        '%ouw}SYAp>BU6Tc$uYe*-K~94IX;$UB2U=(nkmAr4DDPF@;^+#sgX1rFIghz'
    )),
))

CJK_HASHES = _load_hashes((
    (1, 3, (
        '8`8nWG(M(`leJ3A8w}V)40_fLrsEZ`UCqWTcB0E#b+>o>;8eCi;xO}*_uJ*a4J5_r4~fr`>?K_>5AZrHlzQSN_pQxHU;#0%8uZJd'
        'Xf#_OQqkw3%Gk7C4O{uo'
    )),
    (2, 70, (
        '08t|dsCS+-j;rLE8}<5De#)?BX}n4y76lCQio+>h3{!p0sE$*wfm(h;2}5PEqp!GUCF^**$b>~e{<r3G5aN4CUKzp_&EaA0RS+?U'
        'TJz_bXQ3UqRaK-B@N?xX5bQB<$jKZzNHL<adUiz!Fz@Avlj?DV6pswHdhVy=6~M8F__|a*G?<nt`vxE1Z#4_<DgE%5C{K<zS6l@}'
        '6~<?ZkHnZ?lW6lW045(s9`hpCnqSd4n5O284IEw#8{Z#i0rUSiPjf^CGZ3!hp#A8rI0yeSe<mt~_B`y+GBlI%r6~`{9$pIBPR{4('
        'v(=U*a}c<uAa(ILuQRx)HB(PCb<^4JRmA}78^^9K_{g3Jg497r;oS~{rNMb`Hnoc|v%H^-?lIdN2E%<*OBWTV%kR2fW4y7M)Y3of'
        'IIU487Nx4V9<AU8X5aE$)N*S#7;SL{z6ni6d)F`qI{%by{D-L!DG3PJx2nlvMjR&?Xy!Pzzu*8x&tvXMKDWu7v>qTo8-E{)PB`Hz'
        ')C8z`c*>M-VRQ?cBTiSeKS3ol8KqX;aE<LVwIH*Q%j(rl81Gt#A-8q`CDK}gKyqjs@twI6lVWd8N8hPa2a9M#GYMdWhbYQS5MPMk'
        'L4h$D+=^<S;I_dGAyWQZBj<Ml6;Aw5=W<Mo;HE^|L{%9jYp)CanDIU5hq1KgOg|IbO>`@1PHZ@-s4j7iN+ht#*RtTf)(7FlkuH15'
        'hHjZ;oT}YB(!)I=*dL$oN;=<@s$jdJxS*<1t8#I$blQ(Aty1RV>{sk}g;3OFOg(jn=kSIxIU~iyiO+Ec1yI!S!dwCesWEUBdxz=d'
        'Pl6Bd@9$~6^DdO@A*W`1CLQ{HW6gY*z?~4Is{GPuP{DU6)bc^;zM2H^GE4qnBw!!YwQLl20eBYp=TMryQ;(lJaVeJLWN8wSVs+5^'
        'niEH_G1L>GF5yl_GNrT+RrhewL!W5qjhoA1kxOXjh(Fq8$3R9KhHjN5sJqBsR<zxG0qt{pn2&}b5h5s~OP@UAMQAQA-kyJ;Gp9+y'
        'TezCrB04ibCTq>E`zx;`D!P!u155W8_XBBo&9XmMUeR4BNKhVU+fiwu&8r_#a2zepIrn0d3#V!2T}luoVlbVd`4I-6{z<~BsFM1)'
        ';~SLTsM@@+Z!>r$X`<3?WZ?Qna3eh9JBRRSE-p))zog}o;bk*ojSh`pZCB61XyGQjE0hxJkYh&`=)oBuY_)+(*^oYbwi9Nz9mqGu'
        'a7N4rVuv|p(9(XNLbYYhDTR@-`4sbJ(-pl5d-AD^apdUdi^)s*`5^|Ni1h~$Rdy>}&I@N!9OnY*XRst%b!a(%hJ1`v^+Fo{ryA%U'
        '1SZB|0C8E9f*72??2s@9d!|a06e)D&Sd&%eUm0W^K`7h7ab6$QmE{vIEtb^<eeMJI`j^f>SW#i%*_tPfsybcu6BZo1kR)Jo`fv~Y'
        'e~qn{w7M7%(O>~1Hh(OR<S=aFXze%<z2v?vE(#IQfaL604zmDwPN%fUKxQ>)`4g~|J>TNcdxc#})szV3fc5o`7~}+?w5^=GLkg{&'
        ';<$humlXw@%_C;vzlwFgf>+A8TEQZfg9CD+jyV|V%zZ6BUtcP??~88*0|z)GgG0T#{&c2(Z9mO2{s%3~<|afFU$)EG&b+padH0SE'
        'gq0O<xGfy)SWwe&k=zeh92Mb=sPH)_`OjVk{~T1-htTK}C?hAfw=v{QP-^kK80PYw7^)pWF*wB2jV2P(j16?i8-+<Ebskl7$mgF~'
        'x6m~wFZc6hZBu70cWvcykLD!rI0){oGhlsbi2Z#IC6iaNLBralc>{mD2}G_ZnJkm?97#d_6%`i#>%}lv<5h#oy?4;R56+>kQ1LXA'
        'rod$+I=Q2+r3*SD-)`J!vHrN}Jf#il3YEOd;6I*6uNYRTaMAHqpW{h!-m5-0se256GiIo_eSTHvef*3}um36CN<7l&+Dn(RXLRH2'
        'M1tTYZ;L~&#vfh2pPG%RwzzKp10EhvK_{=Q>cyaFW4c&i;oFk?O6uttEZ;3&!o%ucw32#~RGjBV%;&4rq`oM!?{*g4v8IUt--Jlv'
        '!>+aM><Baf)Sh!-xa29I7IRvDLh%mbZUOt<B)_y!!_<tB)9vgk%h^B^Wdk7qJ~)zj_}l2}aSm9XzzG5v#arq&N`Ee~uI(tBHr#%a'
        '>>C#=Q0cdRjNuTkz<78V$&Wq0Fk01X!aV2?zm4x^VFIqw43N{L*om?Y1ISMs%0W#Smphn>R0c#;A!&nKoQM}Ft;rBkbF0wavl<`W'
        '&FXxiMWkj~o_y22@i*`ahS_zy!W%fg^cYQ^KYpoO*Q-!I-WG6Zp(4>Nom&G0aOu<zvB203`{oj9`tZPu*;GMiteoa|)0LvWU%X``'
        '{dN_ErI0mtr&78BdgR!P+TV^25Ebhamjq%vNjFOjSiTWoGLCsI<eIm?lcidr-roM;yz;okV+9D?n@>6t>a3%m-fYrLB8Qnoi>4g-'
        '-!oIlobpYAHOP`;)x6Wm(F9BmE-p7g+i~1YtoT6w;Hdx*09rdT%^&M}shrN!CXu%+3h3|||MpR*jHRIY;qj7Kd{;!-aJ(E_I{mmZ'
        'w^CZrN8H6y;9wnv=u_MJ>Z8hWp4^Xf=Xg$C(TXjpLT&!WBiJyyR)a$vzR_XT?1vzA8uQszyI~L&QX{*SPr3b*NB3-s2!4WiNZX-5'
        '?_&oQY)BCPzAo+1vba{FBj>A@ktCB9u0L6PkE>&S^KkD+YJLSEGPwNwE+MH9xX*t~juFgtdgTL_p93oR^)-Tf@9t5gqpdsJ<MxDv'
        'ZT7+lV+A&fxu8~y;~C$3`EZky9Fym)<t%o<D50L8R$FB6NT_hsT(ama82Y78{*Ou-0=I=XmtiH4c25pP&Dr65mLpYBPF?SW5r>_~'
    )),
    (3, 26, (
        '40)PYpX9gEl@6RrF$@VPM8J*`TrneFW;zkkGD;>k4GziXCp3}xAKNkIJ@fZbA+>q!%Iqz8Af7(>*0nD%68Mu;b^S1CbC@s^`g)4V'
        '?!Q<<`Vc=t?lM}9CQBH{6v!Z^q>w~#Evsp}F8=DIDQn`dSOroKrvE{k`$vGJ9UpO9?a4RbT-q+iz_dI)Q5`BM)`S2&ocY|KntZST'
        'EyW>Sz?3WK)`-tfWCU(ZY2LXxhzc4J8vYvB8~<p)F5Mb61QZ<elY*6!GrM(9Y@32z@oJITUZND!^=^(3I;Yo_pOWv@GnR6lUowe9'
        '7NymJAhxQ<j1vR^-09h0JcLCPRRP)Zmjt0+af<y+e{rhoWd-A<PQo}2ySN6DKNsK1lWwN>jbjN0VCT?}-onvrK!DRjV01KYiFS|A'
        'K^pi*hH{1HCS5^6tBwbyMwJP7SExD3)FpFa1>0gLL7_;W7yDjc)AK#;r6A`G5p$K%WF<3Z1Zn=(>B*ARLJ7hC?Y)T7J@;&bJ8kgw'
        'd2wbN>j+WB3HM#P%({(2PN5PIIo<w<vcsLAOO7<1Vh<C)>6n$Rd$WZ`4Fc8pT9-jDr=JjqvDm*mOD(GP1bYCzzxNVRDb32C)eJ`6'
        'ZFf2MYZ+)r-q5TSfH2uB%HhjIx6%tDA`sx*k9xgEbI>--Dr<v3I;a(T6xt|7RT?$!_I?D(rh$#~o;U10dBWApYljl_4VWrbsdQAz'
        '!W)#xL7sBoiyQuUs`Q%+hr1zD&lrrTs!oY5wT5@l=(*RX^ie%Il-|mu{428Yh;3TD(E-S<hygD**kX4BYb5HitY?-*68PTImbtyU'
        'n*6gezc&<|Jzs+%n08r?vH6V{PA(G@?BRUmjQt(;pKad<{McHn4_$t)*ZlykB2KDHU7@|P34+QM?D2!TuC>WTVCjqb6L!aoB{W}#'
        'P`SzrfjXX_5vR}{>7o<p@d;G19g~r@1%mgVqe;tK(~h7F3o0k1fs;!;mYhsB^Co^u>`xTPn;at{#a5t@7<{Ni{Loi_(SZ|71U$D^'
        '^OG{*me()#SbdsuDw|<Tyy2_zvpu(5F@RIGESRXi'
    )),
    (4, 12, (
        '1+!IQT>Tq+B24dlo*Zkuh=kb@4cf;gqaq*7LdZ$l3{{{lY5;|K1>!_G@8O*H_m}d$w<u#oNQ99Wz0pYKLPKMXKeiC5cBpN<Z>l2g'
        'p1gj;3*rdHi-_P+hc?KXNl%MPo<Sd$oaVrfD`wX`O|GdsHI~VU-u2pajpydCQ<nXP50a?qW(W7-?L&BNaU(QYU6wu;{8+$wCCg+`'
        'UJS^PEh3@Qy0Pd>F={a7r}XxvAQWq+eHoqg*79?Gaw7u}3@R2F<0xfa(D+n*zNB*=`h*ZW7aswUPK!E6n^k;GFtO|}dP7|GEZuSA'
        '=)gIoydS}oH(4%1<)QW~p9vzIzo*m51~j#F61@#5_yayxlj^``!ULc{N#cHqwI&&m&!rGiLL&0*Halw8GtTl!mkG#OA^-Vz%$Q)u'
        ')(ANs-VVN(dF}<6I1OI~%Xzv#8TK%XRS^keZXbd<=>`loL@2h|HObK4;o6|Hn8|0Ld+WodJvov+g|yj%'
    )),
    (5, 1, (
        '&ZI_ox`EVLo(~*QG$n~X(w#N{CbqI*U&<Y+iyG(_'
    )),
    (6, 2, (
        ')SdFhpFY^zn0KoIlMfW50akXfwpXFaKVt8loLshd<4VN!<9bPP+#4CmjYB@uu#nIJSV!%NE7sUxAZj=Y'
    )),
    (10, 1, (
        '3%LX?%UG4M`lvrgdm^@ss$H{{a(aWM?|vJn0U*w!'
    )),
))

AGE_HASHES = _load_hashes((
    (1, 6, (
        'Q%>(6I{!Bf@jVnD`i*y{A=(XmyfiwKUaWwp@E01kdGA9Lkp1TA`V=f-ZY!gTZE_wrktZs{ub59~XM|90e!qGTGZvg5$P5ijn~7i7'
        '>1t!w=Lup`E$qSo$YV!}vPlil9k^hQ3Qz-H2`A`jX$X)pq-2Pf0$)`>ZLcC`w8WeF04;DE0Ki&-Xi^1rn$R!rvA_!$7BLV!gE&!_'
        'xQ>3C3atRncSGi9t*5qLC?xyU%T3O`tr@JU5L_@A'
    )),
    (3, 5, (
        '1W_UzB4hOcQUtPI#3|+6TNg%!mG|ESZ7j4#mD~anL*VxQORbSLVd`zuth&6I&`)hRlScI}aUo+I7amQ!WU>(o4s%<h<y%)M?ad6;'
        'Z;(!-gj$o8a<#hYp>c$flTY=L?3eKvpYIW)M!K0lQ33My`41%DHP}nPPpI`4>N@z^r0Q?38X)21ae;lYrJ|5}H-8Y(`W|QLnXKg_'
    )),
    (4, 5, (
        '0UtSgw~p<&{|febLu#cRaPx_esqWKgc}8%;EJ4(p4y~*ii9nBh*_Wga0nN3k%7|1yv>4;FERKpW7gWZCE^JYY$48X}S;dSeIGX%i'
        'souW=lOdJ|6dFAeNxPCfyhG_}J;04;w?VlA@Jy%EU{nfF909>3n+6oRBsyJV{*JaZgQ!COj@Gz+<R=ocvcc<J^;TOG!RpkUAge3n'
    )),
    (5, 1, (
        '%%;GhF!<8^Mq;I5^CSUi83@ZX>_EGmg^>^ao)|-f'
    )),
    (6, 2, (
        '234XH1ARY-NK9q5=Vl2A8kahg)O_N^A7aq6^r{4sS!}&PLou(<?(@;}i>yfYEKK?9kd!wcs#u`w)fYq^'
    )),
    (7, 1, (
        ')3%W0aHDdW>XM6|Bx;C?v@uj)%q3~jC?-**Qb%H)'
    )),
    (8, 3, (
        '07;lG?Z#SDUSu9RBt3#AoNJpxVt7Fff+I{m7bN~k1A8q`H=&<iW@GA)Sv=S{(WsPsdq>>sB)BllO4_RRb6s*M?Eu<E;5l991T7)&'
        't!wr+_(EOar<ZWzN<8iK'
    )),
    (9, 2, (
        'thDF(K&pWTxE+v`G7i*uGs+d`bhBzqKz?v;zU>k6&1(?HoOeA-1E7Q#?jJf{)(^^`ueLq5I?D?Zm#zVA'
    )),
    (11, 1, (
        'Lu($;xCm-yd~hN?3LktS5pX7%U8;aH2B##S9#YDt'
    )),
))


# Unicode normalization
def _normalize(text, preserve_decimal=False):
    if text.isascii():
        text = text.lower()
        if preserve_decimal:
            text = re.sub(r"(?<=[0-9]),(?=[0-9])", ".", text)
            text = re.sub(r"(?<![0-9])\.|\.(?![0-9])", " ", text)
            return " ".join(re.sub(r"[^a-z0-9.]+", " ", text).split())
        return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())
    text = unicodedata.normalize("NFKC", text).casefold().replace("\u0131", "i")
    result = []
    latin = False
    for char in unicodedata.normalize("NFD", text):
        category = unicodedata.category(char)
        if category == "Cf":
            continue
        if category.startswith("M"):
            if not latin:
                result.append(char)
            continue
        latin = "LATIN" in unicodedata.name(char, "")
        if category == "Nd":
            char = str(unicodedata.decimal(char))
        result.append(char)
    text = unicodedata.normalize("NFC", "".join(result))
    result = []
    for i, char in enumerate(text):
        if char.isalnum() or unicodedata.category(char).startswith("M"):
            result.append(char)
        elif (preserve_decimal and char in ".,\u066b" and 0 < i < len(text)-1
              and text[i-1] in "0123456789" and text[i+1] in "0123456789"):
            result.append(".")
        else:
            result.append(" ")
    return " ".join("".join(result).split())


def _is_cjk(char):
    code = ord(char)
    return (0x3400 <= code <= 0x9FFF or 0x3040 <= code <= 0x30FF
            or 0xAC00 <= code <= 0xD7AF or 0x20000 <= code <= 0x323AF)


def _digest(domain, value):
    return hashlib.sha256((domain + ":" + value).encode("utf-8")).digest()


# Common Cyrillic and Greek lookalikes in mixed-script Latin tokens
_CONFUSABLES = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0445": "x", "\u0443": "y", "\u0456": "i",
    "\u0458": "j", "\u0455": "s", "\u04bb": "h", "\u04cf": "l",
    "\u03b1": "a", "\u03bf": "o", "\u03c1": "p", "\u03b9": "i",
    "\u03ba": "k", "\u03c7": "x", "\u03bd": "v", "\u03c5": "y",
    "\u03b5": "e",
})
_LEET = str.maketrans({"0":"o", "1":"i", "3":"e", "4":"a", "5":"s",
                        "7":"t", "8":"b", "@":"a", "$":"s", "!":"i"})
# Preserve leetspeak symbols for the secondary check.
_RAW_TOKEN = re.compile(r"[\w@$!]+", re.UNICODE)


def _alternate_text(prompt, baseline):
    raw = unicodedata.normalize("NFKC", prompt).casefold()
    if not any(ord(c) in _CONFUSABLES or ord(c) in _LEET for c in raw):
        return baseline
    raw = "".join(c for c in raw if unicodedata.category(c) != "Cf")
    def convert(match):
        token = match.group()
        if not any("LATIN" in unicodedata.name(c, "") for c in token):
            return token
        token = token.translate(_CONFUSABLES)
        # Restrict leet conversion to tokens with at least two Latin letters.
        if sum("LATIN" in unicodedata.name(c, "") for c in token) >= 2:
            # Do not treat trailing exclamation marks as letters.
            core = token.rstrip("!")
            token = core.translate(_LEET) + token[len(core):]
        return token
    alternate = _RAW_TOKEN.sub(convert, raw)
    return baseline if alternate == raw else _normalize(alternate)


def _word_match(text):
    tokens = text.split()
    for size, hashes in WORD_HASHES.items():
        for i in range(len(tokens) - size + 1):
            candidate = " ".join(tokens[i:i + size])
            digest = _digest("word", candidate)
            if digest in hashes:
                return digest
    return None


def _secondary_word_match(text):
    if not re.search(r"[a-z]", text):
        return None
    singles = WORD_HASHES.get(1, ())
    tokens = text.split()
    # Basic plural handling. Skip stems shorter than four characters.
    for token in tokens:
        if token.isascii() and token.isalpha():
            for suffix in ("s", "es"):
                if token.endswith(suffix) and len(token) - len(suffix) >= 4:
                    d = _digest("word", token[:-len(suffix)])
                    if d in singles:
                        return d
    # Check sequences of separated letters
    run = []
    for token in tokens + [""]:
        if len(token) == 1 and token.isascii() and token.isalpha():
            run.append(token)
            continue
        if len(run) >= 3:
            joined = "".join(run)
            for i in range(len(joined)):
                for size in range(3, min(24, len(joined) - i) + 1):
                    d = _digest("word", joined[i:i + size])
                    if d in singles:
                        return d
        run.clear()
    return None


def _cjk_spans(text):
    start = None
    for i, char in enumerate(text):
        if _is_cjk(char):
            if start is None:
                start = i
        elif start is not None:
            yield start, i - 1
            start = None
    if start is not None:
        yield start, len(text) - 1


def _cjk_windows(text, size, spans):
    # Scan only windows containing CJK characters.
    limit = len(text) - size
    previous_end = -1
    for first, last in spans:
        start = max(0, first - size + 1, previous_end + 1)
        end = min(last, limit)
        if start <= end:
            yield from range(start, end + 1)
            previous_end = end


def _cjk_match(text):
    if text.isascii():
        return None
    spans = tuple(_cjk_spans(text))
    if not spans:
        return None
    for size, hashes in CJK_HASHES.items():
        for i in _cjk_windows(text, size, spans):
            d = _digest("cjk", text[i:i + size])
            if d in hashes:
                return d
    return None


_AGE_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)*")


def _age_match(text):
    # Preserve decimal ages and avoid parsing oversized integers.
    for match in _AGE_NUMBER.finditer(text):
        number = match.group()
        integer = number.split(".", 1)[0].lstrip("0") or "0"
        if len(integer) > 2 or int(integer) >= 18:
            continue
        start = match.end()
        separated = start < len(text) and text[start] == " "
        if separated:
            start += 1
        for size, hashes in AGE_HASHES.items():
            end = start + size
            if end > len(text):
                continue
            suffix = text[start:end]
            cjk = any(_is_cjk(c) for c in suffix)
            if not cjk:
                if not separated:
                    continue
                if end < len(text) and (text[end].isalnum() or
                        unicodedata.category(text[end]).startswith("M")):
                    continue
            d = _digest("age", suffix)
            if d in hashes:
                return d
    return None


def _inspect_prompt(prompt):
    """Return the decision code and matching rule digest."""
    if not isinstance(prompt, str):
        return "INVALID_TYPE", None
    if len(prompt) > MAX_PROMPT_LENGTH:
        return "TOO_LONG", None
    if not prompt.strip():
        return "EMPTY", None
    age_text = _normalize(prompt, preserve_decimal=True)
    text = age_text.replace(".", " ")
    if not text:
        return "EMPTY", None
    if len(text) > MAX_PROMPT_LENGTH:
        return "TOO_LONG", None
    for code, matcher in (("WORD", _word_match), ("CJK", _cjk_match)):
        d = matcher(text)
        if d is not None:
            return code, d
    d = _age_match(age_text)
    if d is not None:
        return "AGE", d
    alternate = _alternate_text(prompt, text)
    if len(alternate) > MAX_PROMPT_LENGTH:
        return "TOO_LONG", None
    if alternate != text:
        d = _word_match(alternate)
        if d is not None:
            return "NORMALIZED_WORD", d
    for candidate in (text,) if alternate == text else (text, alternate):
        d = _secondary_word_match(candidate)
        if d is not None:
            return "VARIANT", d
    return "ALLOW", None


def is_prompt_safe(prompt):
    return _inspect_prompt(prompt)[0] == "ALLOW"


class SafetyChecker:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prompt": (
            "STRING", {
                "forceInput": True, "multiline": True,
                "tooltip": "Text to check before generation. Allowed text is returned unchanged; restricted text stops execution.",
            }
        )}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("STRING",)
    FUNCTION = "check_prompt"
    CATEGORY = "SOLRICKS/Safety"
    DESCRIPTION = (
        "Rule-based text prompt filtering. No model required. "
        "Does not inspect generated images or videos or guarantee content safety."
    )

    @classmethod
    def IS_CHANGED(cls, prompt):
        return float("nan")

    def check_prompt(self, prompt):
        code, digest = _inspect_prompt(prompt)
        if code == "ALLOW":
            return (prompt,)
        if code == "INVALID_TYPE":
            raise RuntimeError("Invalid prompt: expected text.")
        if code == "EMPTY":
            raise RuntimeError("Prompt is empty.")
        if code == "TOO_LONG":
            raise RuntimeError("Prompt exceeds the allowed length.")
        # Log rule ID without exposing prompt text.
        log.warning("[SOLRICKS Safety] Blocked (%s, rule=%s).", code, digest.hex()[:12])
        raise RuntimeError("Content restricted.")


NODE_CLASS_MAPPINGS = {"SolricksSafetyChecker": SafetyChecker}
NODE_DISPLAY_NAME_MAPPINGS = {"SolricksSafetyChecker": "Safety Checker"}
