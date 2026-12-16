# Plan check on the plans of runs/musique100_balanced/bge_v4_replan

| plans | questions | EM correct | EM |
|---|---|---|---|
| flagged | 45 | 13 | 0.289 |
| not flagged | 55 | 23 | 0.418 |

| rule | flagged questions | of them EM correct |
|---|---|---|
| entity | 14 | 4 |
| placeholder | 19 | 4 |
| merged | 25 | 10 |

## Flagged plans

### `2hop__153532_45326` (EM 0)
Q: How many episodes are in season 5 of the series The Bag or the Bat is part of?
names: ['Bag or the Bat']
plan:
  - How many episodes are in season 5 of the series The Bag or the Bat?
problems:
  - the plan has 1 step(s); this question needs at least 2: find each unnamed entity in its own step

### `2hop__822113_91104` (EM 1)
Q: What is the experimental satellite which was the forerunner to the communication satellite of the operator of GSAT-7 called?
names: ['GSAT-7']
plan:
  - Who is the operator of GSAT-7?
  - What is the experimental satellite which was the forerunner to the communication satellite of [R1] called?
problems:
  - R2 describes an entity without naming it ("tal satellite which was …"); find that entity in its own step and refer to it with [Rk]

### `3hop1__765565_326948_86925` (EM 0)
Q: What is the symbols of the Saints from the place where Here Come the Girl's performer was born called?
names: ["Here Come the Girl's", 'Saints']
plan:
  - Who is the performer of the song 'Here Come the Girl'?
  - Where was [R1] born?
  - What are the symbols of the saints from [R2]?
problems:
  - the name "Here Come the Girl's" from the question is not written exactly in any step

### `3hop2__304722_297619_63959` (EM 0)
Q: When was the last time Cian Hughton's team beat the 1894–95 FA Cup winner?
names: ["Cian Hughton's", '95 FA Cup', '1894']
plan:
  - Who was the winner of the 1894–95 FA Cup?
  - When did Cian Hughton's team last beat [R1]?
problems:
  - the name "95 FA Cup" from the question is not written exactly in any step
  - the name "1894" from the question is not written exactly in any step

### `4hop1__130404_59747_211319_557671` (EM 0)
Q: Which county shares a border with the county where the most populous city in the state where WDXQ can be found is located?
names: ['WDXQ']
plan:
  - What is the state where WDXQ can be found?
  - What is the most populous city in [R1]?
  - Which county shares a border with the county where [R2] is located?
problems:
  - R1 describes an entity without naming it ("the state where WDXQ …"); find that entity in its own step and refer to it with [Rk]

### `4hop1__163763_49925_13759_736921` (EM 0)
Q: Where is the district that the person who wanted to reform and address Jesus Varela's religion preached a sermon on Marian devotion before his death located?
names: ["Jesus Varela's", 'Marian']
plan:
  - Who is the person who wanted to reform and address Jesus Varela's religion?
  - In which district did [R1] preach a sermon on Marian devotion before his death?
problems:
  - R1 describes an entity without naming it ("the person who wanted …"); find that entity in its own step and refer to it with [Rk]

### `4hop1__39871_314549_131976_90181` (EM 1)
Q: What is the deepest part of the ocean by the state where Main Street Station is located?
names: ['Main Street Station']
plan:
  - What is the state where Main Street Station is located?
  - What is the deepest part of the ocean in [R1]?
problems:
  - R1 describes an entity without naming it ("the state where Main …"); find that entity in its own step and refer to it with [Rk]

### `4hop1__88342_75218_128008_46748` (EM 0)
Q: The MLB MVP award is given out after a competition where a team has played the most games. What is the longest win streak in the history of league that team plays for?
names: ['MLB MVP']
plan:
  - What is the longest win streak in the history of the MLB?
  - Which MLB team holds the record for the most games played in a season?
problems:
  - the name "MLB MVP" from the question is not written exactly in any step
  - R2 depends on R1 but does not write [R1] where R1's answer goes

### `4hop2__105527_14670_8987_8974` (EM 0)
Q: Country A developed the ZH-29 and invaded Country B because their military branch that the Air Defense Artillery is a branch of was unprepared. Country B was the only communist country to have an embassy where?
names: ['Air Defense Artillery', 'Country B', 'ZH-29']
plan:
  - Where was the embassy of Country B located?
  - Which country developed the ZH-29?
  - What is the relationship between Country A and Country B in terms of the invasion?
  - Which military branch is the Air Defense Artillery a part of?
  - What was the state of the Air Defense Artillery that led to the invasion?
problems:
  - R3 depends on R2 but does not write [R2] where R2's answer goes
  - R5 depends on R3 but does not write [R3] where R3's answer goes
  - R5 depends on R4 but does not write [R4] where R4's answer goes
  - R5 describes an entity without naming it ("nse Artillery that led …"); find that entity in its own step and refer to it with [Rk]

### `2hop__132472_684936` (EM 0)
Q: The company making ALARM follows which company?
names: ['ALARM']
plan:
  - Who is the parent company of ALARM?
problems:
  - the plan has 1 step(s); this question needs at least 2: find each unnamed entity in its own step

### `2hop__511176_22458` (EM 0)
Q: What does the acronym of the organization Danish Football Union is part of stand for?
names: ['Danish Football Union']
plan:
  - What is the acronym of the organization Danish Football Union is part of?
problems:
  - the plan has 1 step(s); this question needs at least 2: find each unnamed entity in its own step

### `2hop__75207_365216` (EM 1)
Q: In which province is San Clemente, from the country where Fuser and Alberto meet the indigenous couple who were traveling to look for work?
names: ['Fuser and Alberto', 'San Clemente']
plan:
  - Where do Fuser and Alberto meet the indigenous couple who were traveling to look for work?
  - In which province is San Clemente?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes
  - R1 describes an entity without naming it ("ous couple who were …"); find that entity in its own step and refer to it with [Rk]

### `2hop__796221_18803` (EM 0)
Q: What did MV Rapana's owner announce it was the process of doing in April 2010?
names: ["MV Rapana's", 'April 2010']
plan:
  - Who was the owner of MV Rapana?
  - What process was the owner of MV Rapana announcing in April 2010?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes

### `2hop__82910_75184` (EM 0)
Q: Who played the girlfriend of Alex P. Keaton's actor on Family Ties in Back to the Future?
names: ['Family Ties in Back to the Future', "Alex P. Keaton's"]
plan:
  - Who played Alex P. Keaton in Family Ties?
  - Who played the girlfriend of [R1]'s character in Back to the Future?
problems:
  - the name "Family Ties in Back to the Future" from the question is not written exactly in any step

### `3hop1__106688_160713_77246` (EM 0)
Q: What is the Arabic dictionary meaning, of the word for the majority religion in the part of British India, that became India when the country that released Mushkil was created?
names: ['British India', 'Mushkil', 'Arabic']
plan:
  - What is the majority religion in the part of British India that became India when the country that released Mushkil was created?
  - What is the Arabic dictionary meaning of [R1]?
problems:
  - R1 describes an entity without naming it ("ish India that became …"); find that entity in its own step and refer to it with [Rk]
  - R1 describes an entity without naming it ("the country that released …"); find that entity in its own step and refer to it with [Rk]

### `3hop1__109422_720914_27537` (EM 0)
Q: Why did Roncalli leave the place of death of The Punishment of Tythus' creator?
names: ['Punishment of Tythus', 'Roncalli']
plan:
  - Who is the creator of The Punishment of Tythus?
  - Where did the creator of The Punishment of Tythus die?
  - Who is Roncalli?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes

### `3hop1__129675_39743_24526` (EM 0)
Q: What is the average daytime temperature in the region where Richmond is found, in the state where WGCK-FM is located?
names: ['Richmond', 'WGCK-FM']
plan:
  - What state is WGCK-FM located in?
  - What is the average daytime temperature in [R1]?
problems:
  - the name "Richmond" from the question is not written exactly in any step

### `3hop1__147162_131905_41948` (EM 0)
Q: Besides the body of water by the city where Erwin Speckler died, and the Irish Channel, what else was lowered in the last cold phase?
names: ['Erwin Speckler', 'Irish Channel']
plan:
  - Where did Erwin Speckler die?
  - What body of water is by the city where Erwin Speckler died?
  - What was lowered in the last cold phase besides the body of water by the city where Erwin Speckler died and the Irish Channel?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes
  - R3 depends on R1 but does not write [R1] where R1's answer goes
  - R3 depends on R2 but does not write [R2] where R2's answer goes
  - R2 describes an entity without naming it ("the city where Erwin …"); find that entity in its own step and refer to it with [Rk]
  - R3 describes an entity without naming it ("the city where Erwin …"); find that entity in its own step and refer to it with [Rk]

### `3hop1__228_237521_291682` (EM 1)
Q: Who is the wife of the man who produced the documentary of the pop star who influenced Beyonce?
names: ['Beyonce']
plan:
  - Who is the pop star who influenced Beyoncé?
  - Who produced the documentary of [R1]?
  - Who is the wife of [R2]?
problems:
  - the name "Beyonce" from the question is not written exactly in any step
  - R1 describes an entity without naming it ("pop star who influenced …"); find that entity in its own step and refer to it with [Rk]

### `3hop1__33845_42197_18397` (EM 0)
Q: Where did the arguer that the country Directive 10/2 called for actions against had become an imperialist power declare he would intervene in the Korean conflict?
names: ['Directive 10', 'Korean']
plan:
  - What country was Directive 10/2 about?
  - Who argued that the country [R1] called for actions against had become an imperialist power?
  - Where did [R2] declare he would intervene in the Korean conflict?
problems:
  - the name "Directive 10" from the question is not written exactly in any step

### `3hop1__458916_665330_47686` (EM 0)
Q: Where do greyhound buses leave from in the city where the performer of Spirit If... was formed?
names: ['Spirit If']
plan:
  - Where was the band Spirit formed?
  - Where do greyhound buses leave from in [R1]?
problems:
  - the name "Spirit If" from the question is not written exactly in any step

### `3hop1__672543_503371_21711` (EM 1)
Q: When was the Palau de la Generalitat built in the place of death of Martin, of the region containing Piedratajada?
names: ['Palau de la Generalitat', 'Piedratajada', 'Martin']
plan:
  - When did Martin die?
  - Where did Martin die?
  - What is the region containing Piedratajada?
  - When was the Palau de la Generalitat built?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes
  - R4 depends on R2 but does not write [R2] where R2's answer goes
  - R4 depends on R3 but does not write [R3] where R3's answer goes

### `3hop1__818422_160545_60577` (EM 0)
Q: Where did they film The Beach in the country where Beatrice Heuser was born?
names: ['Beatrice Heuser', 'Beach']
plan:
  - Where was Beatrice Heuser born?
  - Where was The Beach filmed?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes

### `3hop1__847420_720378_15538` (EM 1)
Q: When did the state, that contains the county where Elmo is found, reinstate the death penalty?
names: ['Elmo']
plan:
  - What is the county where Elmo is found?
  - Which state contains the county found in R1?
  - When did [R2] reinstate the death penalty?
problems:
  - R1 describes an entity without naming it ("the county where Elmo …"); find that entity in its own step and refer to it with [Rk]

### `3hop2__106842_30645_84681` (EM 0)
Q: When did the people who first settled the Delaware Valley come to the country which produced the show @Seven?
names: ['Delaware Valley', 'Seven']
plan:
  - When did the people who first settled the Delaware Valley come to the country?
  - Which country produced the show @Seven?
problems:
  - the name "Seven" from the question is not written exactly in any step
  - R1 describes an entity without naming it ("the people who first …"); find that entity in its own step and refer to it with [Rk]

### `3hop2__855821_467331_162182` (EM 0)
Q: In what region of the country where Lam Dong is located is the city where Zone 5 Military Museum is found?
names: ['Zone 5 Military Museum', 'Lam Dong']
plan:
  - Where is Lam Dong located?
  - In what region of the country is the city where Zone 5 Military Museum is located?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes
  - R2 describes an entity without naming it ("the city where Zone …"); find that entity in its own step and refer to it with [Rk]

### `4hop1__178366_229349_66759_75165` (EM 0)
Q: There is a state A where Storm of the Century was filmed based on the book by the author who wrote a short story featuring the author of This Is My God. What is the population of state A?
names: ['Storm of the Century', 'My God']
plan:
  - Who is the author of the short story featuring the author of This Is My God?
  - Who is the author of This Is My God?
  - In which state was the book 'Storm of the Century' filmed?
  - What is the population of [R3]?
problems:
  - the name "Storm of the Century" from the question is not written exactly in any step
  - R2 depends on R1 but does not write [R1] where R1's answer goes
  - R3 depends on R2 but does not write [R2] where R2's answer goes

### `4hop1__21282_692112_214799_259594` (EM 1)
Q: What is the abbreviation for Angela Merkel's original home country that once had border troops called the Deutsche Grenzpolizei?
names: ['Deutsche Grenzpolizei', "Angela Merkel's"]
plan:
  - What is Angela Merkel's original home country?
  - What is the abbreviation for [R1]?
problems:
  - the name "Deutsche Grenzpolizei" from the question is not written exactly in any step

### `4hop1__341777_508773_85832_745702` (EM 1)
Q: Who was the child of the Italian navigator who sailed for England, and explored the eastern coast of the continent where the birthplace of Eduardo Cuervo is found?
names: ['Eduardo Cuervo', 'Italian', 'England']
plan:
  - Who was the Italian navigator who sailed for England and explored the eastern coast of a continent where the birthplace of Eduardo Cuervo is found?
  - Who was the child of [R1]?
problems:
  - R1 describes an entity without naming it ("ian navigator who sailed …"); find that entity in its own step and refer to it with [Rk]
  - R1 describes an entity without naming it ("f a continent where the …"); find that entity in its own step and refer to it with [Rk]

### `4hop1__342858_131850_33952_33939` (EM 1)
Q: What was the population in 1900 of the second largest city in the US state having the Library District of the county containing Yuma?
names: ['Library District', '1900', 'Yuma']
plan:
  - Which US state contains the county with Yuma?
  - What is the second largest city in [R1]?
  - What was the population of [R2] in 1900?
problems:
  - the name "Library District" from the question is not written exactly in any step

### `4hop1__37608_32392_823060_610794` (EM 0)
Q: Which county has the location that shares a border with the city that became the state capital of where Representative Thomas Tucker was from?
names: ['Representative Thomas Tucker']
plan:
  - Where was Representative Thomas Tucker from?
  - What city became the state capital of [R1]?
  - Which county has the location that shares a border with [R2]?
problems:
  - R3 describes an entity without naming it ("the location that shares …"); find that entity in its own step and refer to it with [Rk]

### `4hop1__58323_375563_161848_83118` (EM 0)
Q: When does daylight savings end in the country near the country where the author of The Book Thief is from?
names: ['Book Thief']
plan:
  - Who is the author of The Book Thief?
  - Which country is the author of The Book Thief from?
  - Which country is near [R2]?
  - When does daylight savings end in [R3]?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes

### `4hop1__708184_153080_33897_81096` (EM 1)
Q: Who won the Indy Car Race in the largest populated city of the state where the performer of The Black Saint and the Sinner Lady is from?
names: ['Black Saint and the Sinner Lady', 'Indy Car Race']
plan:
  - Who is the performer of The Black Saint and the Sinner Lady?
  - What is the largest populated city in the state where [R1] is from?
  - Who won the Indy Car Race in [R2]?
problems:
  - R2 describes an entity without naming it ("the state where [R1] …"); find that entity in its own step and refer to it with [Rk]

### `4hop1__72247_497223_15840_36002` (EM 0)
Q: What are the Genesis's advantages over the game platform with a 3 letter name abbreviation, featuring a game named after the league that chooses where the Super Bowl is held?
names: ['Super Bowl', "Genesis's"]
plan:
  - What is the game platform with a 3-letter name abbreviation?
  - What is the name of the league that chooses where the Super Bowl is held?
  - What are the advantages of the Genesis over [R1]?
problems:
  - R2 describes an entity without naming it ("the league that chooses …"); find that entity in its own step and refer to it with [Rk]

### `4hop1__93963_170667_443779_52195` (EM 1)
Q: Who is the president of the newly declared independent country, that established the Timor Leste Commission of Truth and Friendship, with the country containing the airport that includes Lion Air?
names: ['Timor Leste Commission of Truth and Friendship', 'Lion Air']
plan:
  - What is the newly declared independent country that established the Timor Leste Commission of Truth and Friendship?
  - Which airport in the country containing the airport that includes Lion Air is being referred to?
  - What is the name of the airport that includes Lion Air in the country from R1?
  - Who is the president of the country from R1?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes
  - R1 describes an entity without naming it ("ent country that established …"); find that entity in its own step and refer to it with [Rk]
  - R3 describes an entity without naming it ("the airport that includes …"); find that entity in its own step and refer to it with [Rk]

### `4hop2__9988_158279_70784_61381` (EM 0)
Q: When was the region immediately north of the region prevailing with the disgrace of the Near East and the final destination for the export crops established?
names: ['Near East']
plan:
  - What region was prevailing with the disgrace of the Near East?
  - When was the region immediately north of [R1] established?
  - What was the final destination for the export crops of the region immediately north of the region prevailing with the disgrace of the Near East?
problems:
  - R3 depends on R1 but does not write [R1] where R1's answer goes

### `4hop3__129456_29339_508306_70744` (EM 0)
Q: Between the state university in the state without North Point Mall and where Edwards won the primary and the university in Fort Hill's town which has the more national championships?
names: ['North Point Mall', "Fort Hill's", 'Edwards']
plan:
  - Which state does not have North Point Mall?
  - What is the state university in [R1]?
  - In which state did Edwards win the primary?
  - What is the university in the town of Fort Hill?
  - How many national championships does [R4] have?
  - What is the university in the state where Edwards won the primary?
problems:
  - R6 depends on R3 but does not write [R3] where R3's answer goes
  - R6 describes an entity without naming it ("the state where Edwards …"); find that entity in its own step and refer to it with [Rk]

### `4hop3__275416_24325_156850_10557` (EM 0)
Q: Despite being located in East Belgium, the Carnival of the birth place of Guido Maus harks purely to an area. What was the language having the same name as this area of the era with Fastrada's spouse's name later known as?
names: ['East Belgium', 'Guido Maus', "Fastrada's", 'Carnival']
plan:
  - What is the birthplace of Guido Maus?
  - What is the name of the area to which the Carnival of [R1] harks?
  - What is the language having the same name as the area from [R2]?
  - What is the spouse's name of Fastrada?
problems:
  - the name "East Belgium" from the question is not written exactly in any step

### `4hop3__316459_41402_145922_13584` (EM 0)
Q: Besides areas of the country gaining control of Florida after the conflict Charles Edmund Nugent participated in, what other differences exist between where Carlos Barral died and Real Madrid?
names: ['Charles Edmund Nugent', 'Carlos Barral', 'Real Madrid', 'Florida']
plan:
  - Which conflict did Charles Edmund Nugent participate in?
  - What areas of the country gained control of Florida after the conflict Charles Edmund Nugent participated in?
  - Where did Carlos Barral die?
  - Where is Real Madrid located?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes

### `4hop3__322354_466199_695123_72134` (EM 1)
Q: When did the city that WIZE is licensed to broadcast to, become the capital of the state, that contains the county where the Battle of Rich Mountain occurred?
names: ['Battle of Rich Mountain', 'WIZE']
plan:
  - Where is WIZE licensed to broadcast to?
  - When did [R1] become the capital of the state?
  - In which county did the Battle of Rich Mountain occur?
  - Which state contains the county where the Battle of Rich Mountain occurred?
problems:
  - R4 depends on R3 but does not write [R3] where R3's answer goes
  - R4 describes an entity without naming it ("the county where the …"); find that entity in its own step and refer to it with [Rk]

### `4hop3__373866_5189_31809_86687` (EM 0)
Q: A country was in effective control of both political and military functions of the organization the People's Socialist Republic of Albania belonged. When did this country agree to a unified Germany inside the organization that killed Gaddafi's grandsons?
names: ["People's Socialist Republic of Albania", "Gaddafi's", 'Germany']
plan:
  - When did unified Germany occur?
  - Which country was in effective control of both political and military functions of the organization the People's Socialist Republic of Albania belonged?
  - When did this country agree to a unified Germany inside the organization that killed Gaddafi's grandsons?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes
  - R3 depends on R1 but does not write [R1] where R1's answer goes
  - R3 depends on R2 but does not write [R2] where R2's answer goes
  - R3 describes an entity without naming it ("the organization that killed …"); find that entity in its own step and refer to it with [Rk]

### `4hop3__661103_698586_57596_54362` (EM 0)
Q: Who burned down the city where the artist who recorded Dunn Dunn died, during the war that saw the introduction of income tax in the U.S.?
names: ['Dunn Dunn']
plan:
  - When was income tax introduced in the U.S.?
  - Who is the artist who recorded Dunn Dunn?
  - Where did [R2] die?
  - Which city was burned down during the war that started in [R1]?
problems:
  - R2 describes an entity without naming it ("the artist who recorded …"); find that entity in its own step and refer to it with [Rk]
  - R4 describes an entity without naming it ("the war that started …"); find that entity in its own step and refer to it with [Rk]

### `4hop3__719125_132409_223216_35031` (EM 0)
Q: In the top five largest urban areas in the US state in which the band performing Scars was formed, where does the city having Pathology rank?
names: ['Pathology', 'Scars']
plan:
  - In which US state was the band performing Scars formed?
  - What are the top five largest urban areas in [R1]?
  - Where does the city having Pathology rank among the top five largest urban areas in [R1]?
problems:
  - R3 depends on R2 but does not write [R2] where R2's answer goes

### `4hop3__827497_354093_254885_76356` (EM 1)
Q: The Pee Dee River leads to a bay which leads to an ocean. Who led an attempt to link that ocean with the Pacific via a canal through the continental region containing the El Valle volcano?
names: ['Pee Dee River', 'El Valle', 'Pacific']
plan:
  - Which ocean is the Pee Dee River ultimately connected to?
  - What is the name of the canal that was attempted to link the [R1] with the Pacific Ocean?
  - Who led an attempt to build the [R2] canal?
problems:
  - the name "El Valle" from the question is not written exactly in any step
  - R2 describes an entity without naming it ("the canal that was …"); find that entity in its own step and refer to it with [Rk]

### `4hop3__857_846_613770_7713` (EM 0)
Q: How long was the place where the Yongle Emperor greeted the person to whom the edict was addressed the capitol of the area where Guangling District was located?
names: ['Guangling District', 'Yongle Emperor']
plan:
  - Where was Guangling District located?
  - What was the capital during the time of the Yongle Emperor?
  - How long was the capital [R2]?
problems:
  - R2 depends on R1 but does not write [R1] where R1's answer goes
