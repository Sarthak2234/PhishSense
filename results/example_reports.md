# Example PhishSense reports

## Source: Nazario | true label: phishing/spam

**Subject:** Confirm Your recent Transactions  
**Sender:** "American Express   " <david231@wsu.edu>  
**Body (first 300 chars):** Request to Update Your Email                	  	      	    	  	         To protect your account, we are writing to confirm a recent activity on your account.    We received a request to update your primary email on file to su******m@gmail.com    If you requested this changes, no further action is re

```
Verdict: PHISHING (P(phishing) = 0.59, threshold 0.38).
- Indicator 'account' (text branch): Legitimate organisations rarely ask users to confirm passwords, log in through an emailed link, or update account or billing information by email. Requests to verify or update an account are a typical phishing lure. [KB03]
- Indicator 'digits in the sender's local part' (header branch): Messages that claim to come from a company or institution but are sent from a free webmail address, or from an address with random characters, deserve suspicion. [KB08]
- Indicator 'urgency phrases' (header branch): Phishing messages often create a false sense of urgency, such as a deadline, an account suspension or a threat of penalties, so that the reader acts before thinking or checking. [KB01]
Sources: [KB03] FTC - How to Recognize and Avoid Phishing Scams - https://consumer.ftc.gov/articles/how-recognize-and-avoid-phishing-scams; [KB08] NCSC - Phishing attacks: defending your organisation - https://www.ncsc.gov.uk/guidance/phishing; [KB01] FTC - How to Recognize and Avoid Phishing Scams - https://consumer.ftc.gov/articles/how-recognize-and-avoid-phishing-scams
Advice: do not click links or reply; verify with the organisation through a known channel [KB32].
```
Branch scores: {'text': 0.4584, 'header': 0.6107, 'url_max': 0.0, 'has_url': 0} | latency: {'classify': 6.6, 'explain': 21.5, 'rag': 81.6, 'total': 109.8}

## Source: Nigerian_Fraud | true label: phishing/spam

**Subject:** MUTUAL BUSINESS RELATIONSHIP-STRICTLY CONFIDENTIAL  
**Sender:** DR. BELLO MUSA <dr_bellomusa01@omaninfo.com>  
**Body (first 300 chars):** FROM THE DESK OF DR. BELLO MUSA N N P C.     ATTN,       MUTUAL BUSINESS RELATIONSHIP-STRICTLY CONFIDENTIAL   I am Dr. BELLO MUSA.The chief accountant of The  Nigeria National Petroleum Corporation (NNPC) and I head five man tender board in charge of contract award and payments approvals.I came to k

```
Verdict: PHISHING (P(phishing) = 1.00, threshold 0.38).
- Indicator 'dollars' (text branch): Advance-fee scams promise a large sum of money, an inheritance or a business deal in exchange for the victim's help, bank details or an upfront fee. [KB19]
- Indicator 'digits in the sender's local part' (header branch): Messages that claim to come from a company or institution but are sent from a free webmail address, or from an address with random characters, deserve suspicion. [KB08]
Sources: [KB19] FTC - Fake Prize, Sweepstakes, and Lottery Scams - https://consumer.ftc.gov/articles/fake-prize-sweepstakes-and-lottery-scams; [KB08] NCSC - Phishing attacks: defending your organisation - https://www.ncsc.gov.uk/guidance/phishing
Advice: do not click links or reply; verify with the organisation through a known channel [KB32].
```
Branch scores: {'text': 0.9453, 'header': 0.6368, 'url_max': 0.0, 'has_url': 0} | latency: {'classify': 19.0, 'explain': 25.8, 'rag': 45.2, 'total': 89.9}

## Source: SpamAssasin | true label: legitimate

**Subject:** Re: The Big Jump  
**Sender:** Ned Jackson Lovely <fork@qu.to>  
**Body (first 300 chars):** On Mon, Sep 09, 2002 at 11:01:22AM -0700, John Hall wrote: > Why so fast?  Normal terminal velocity is much slower.  Terminal velocity can be calculated by $v_{T} = \sqrt{\frac{2mg}{CpA}}$ where C is an experimentally determined coefficient, p is the density of the air, and A is the area of the obje

```
Verdict: LEGITIMATE (P(phishing) = 0.00, threshold 0.38).
No strong phishing indicators outweighed the legitimate signals.
Main signals towards legitimate: 'subject written largely in capitals', 'message length', 'the'.
```
Branch scores: {'text': 0.0746, 'header': 0.0338, 'url_max': 0.0, 'has_url': 0} | latency: {'classify': 15.8, 'explain': 20.7, 'rag': 0.0, 'total': 36.5}

## Source: Enron | true label: legitimate

**Subject:** grades  
**Sender:**   
**Body (first 300 chars):** pam , another term paper : john ganguzza neeraj hingorani grant johnson duane maue rishad patel eric van stone palo yoshiuro grade : a please , confirm . vince

```
Verdict: LEGITIMATE (P(phishing) = 0.03, threshold 0.38).
No strong phishing indicators outweighed the legitimate signals.
Main signals towards legitimate: 'vince', 'john', 'sender header presence'.
```
Branch scores: {'text': 0.1438, 'header': 0.4424, 'url_max': 0.0, 'has_url': 0} | latency: {'classify': 8.3, 'explain': 15.2, 'rag': 0.0, 'total': 23.5}

## Source: CEAS_08 | true label: legitimate

**Subject:** Re: meta rules doesn't work on some special version.  
**Sender:** Matt Kettler <sgngcnuc_vg@verizon.net>  
**Body (first 300 chars):** Penghui Wang wrote: > >>   > I have tested via the sendmail command: > > #sendmail wangph < none-subject > #sendmail wangph < have-subject > > #cat none-subject > This is the message body. > > #cat have-subject > Subject: This is the message subject > > This is the message body. > > Both of them mar

```
Verdict: LEGITIMATE (P(phishing) = 0.00, threshold 0.38).
No strong phishing indicators outweighed the legitimate signals.
Main signals towards legitimate: 'the', 'spamassassin', 'thanks'.
```
Branch scores: {'text': 0.0208, 'header': 0.3938, 'url_max': 0.0, 'has_url': 0} | latency: {'classify': 9.0, 'explain': 21.0, 'rag': 0.0, 'total': 30.0}

## Source: CEAS_08 | true label: phishing/spam

**Subject:** Our target is your happy life p q y  
**Sender:** Josef Nash <freezers@nna.niedersachsen.de>  
**Body (first 300 chars):** Accept the correct decision - be better!  Contrary to common opinion the man much more sensitive of the women. And if them something does not suit in itself they can become very much closed. The most serious question is an relation with the women. The women like str yzc ong, self-assured the men. If

```
Verdict: PHISHING (P(phishing) = 1.00, threshold 0.38).
- Indicator 'sender header presence' (header branch): Messages that claim to come from a company or institution but are sent from a free webmail address, or from an address with random characters, deserve suspicion. [KB08]
Sources: [KB08] NCSC - Phishing attacks: defending your organisation - https://www.ncsc.gov.uk/guidance/phishing
Advice: do not click links or reply; verify with the organisation through a known channel [KB32].
```
Branch scores: {'text': 0.9516, 'header': 0.1649, 'url_max': 0.0, 'has_url': 0} | latency: {'classify': 9.5, 'explain': 21.1, 'rag': 50.3, 'total': 80.9}

## Source: Enron | true label: phishing/spam

**Subject:** jackrabbit vibrator  
**Sender:**   
**Body (first 300 chars):** as seen on hbo ' s " sex and the city " http : / / www . butterwebsite . com / pl / this classic vibrator is a womans best friend . . . the jack rabbit vibrator is a dual control multi - speed vibrating and rotating 7 1 / 2 " x 1 1 / 2 " vibrator . made of a bright pink , pliant jelly , the tip i

```
Verdict: PHISHING (P(phishing) = 1.00, threshold 0.38).
- Indicator 'subject written largely in capitals' (header branch): insufficient evidence in the knowledge base. [unsupported]
Advice: do not click links or reply; verify with the organisation through a known channel [KB32].
```
Branch scores: {'text': 0.9619, 'header': 0.2723, 'url_max': 0.0, 'has_url': 0} | latency: {'classify': 17.1, 'explain': 17.9, 'rag': 42.6, 'total': 77.6}

## Source: hand-written test | true label: phishing/spam

**Subject:** URGENT: Your account has been suspended  
**Sender:** PayPal Security <alert@paypa1-secure.tk>  
**Body (first 300 chars):** Dear customer, we detected unusual activity. Verify your account within 24 hours or it will be locked. Click here: http://192.168.4.12/paypal.com/login/verify?id=8823

```
Verdict: PHISHING (P(phishing) = 1.00, threshold 0.38).
- Indicator 'account' (text branch): Legitimate organisations rarely ask users to confirm passwords, log in through an emailed link, or update account or billing information by email. Requests to verify or update an account are a typical phishing lure. [KB03]
- Indicator 'click here' (text branch): Instructions to click a link or button to resolve a problem, claim a reward or view a document are the core action phishing emails try to provoke. [KB26]
- Indicator 'links point to a domain different from the sender' (header branch): When links in an email point to a domain that differs from the sender's domain or from the organisation named in the text, the link may be malicious. Hover over links to see the real destination. [KB10]
- Indicator 'digits in the host name' (url branch): Attackers register domains that look like real ones, using misspellings, extra words, hyphens or a brand name placed in a subdomain or path, so that a quick glance appears legitimate. [KB14]
Sources: [KB03] FTC - How to Recognize and Avoid Phishing Scams - https://consumer.ftc.gov/articles/how-recognize-and-avoid-phishing-scams; [KB26] MITRE ATT&CK T1566 - Phishing - https://attack.mitre.org/techniques/T1566/; [KB10] FTC - How to Recognize and Avoid Phishing Scams - https://consumer.ftc.gov/articles/how-recognize-and-avoid-phishing-scams; [KB14] MITRE ATT&CK T1583.001 - Acquire Infrastructure: Domains - https://attack.mitre.org/techniques/T1583/001/
Advice: do not click links or reply; verify with the organisation through a known channel [KB32].
```
Branch scores: {'text': 0.9929, 'header': 0.9988, 'url_max': 0.9998, 'has_url': 1} | latency: {'classify': 25.5, 'explain': 67.8, 'rag': 75.3, 'total': 168.7}
