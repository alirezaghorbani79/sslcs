# Which intents need the same procedure? (banking77)

Below is every intent of the dataset with example customer messages. Group the intents that a support agent would resolve **with the same steps**: the same information to collect, the same checks and the same actions. An intent that needs its own procedure stays alone. Judge the procedure, not the topic: in a hotel, 'what time is check-out?' and 'please extend my stay' share a topic but need different steps.

Write the groups into `configs/merges/banking77.json`, e.g. `"groups": [["intent_a", "intent_b"]]`, fill in `"annotator"`, and set `"blind": true` only if you have not seen any experiment result.

## Refund_not_showing_up

- Why isn't a recent refund on my statement?
- when should I receive my refund
- Im not sure if a seller is giving me my money back! I asked them to refund my money for the item but It's been a week now and still nothing has been given back to me. Can you resolve this for me?
- I still haven't seen a refund on my account
- I requested a refund from Next because the dress I purchased had three arm holes. They said they sent the refund last Wednesday which is nearly a week ago and I still don't have it.  Why not?

## activate_my_card

- I just got my new card, how do I activate it?
- I need to activate my card.
- Card activation steps
- Please help me with the activation of the new card.
- How do I active this card?

## age_limit

- How old do my kids need to be to use your service?
- What's the youngest I can be to open an account?
- Would I be able to get an account for my child?
- Can I open a bank account for my newborn baby?
- Can I get an account for my daughter?

## apple_pay_or_google_pay

- My Google pay top up isn't working. Help.
- I want to top up from my Apple Watch, can I?
- where do I top up my google pay?
- How do I troubleshoot Google pay top up?
- I got my American Express in Apple Pay, why is top up not working in my country?

## atm_support

- Is there a list of ATMs that take this card?
- If I have this card, which ATMs can I go to?
- Where is the closest ATM I can use?
- what are the locations i can withdraw money
- Where are the ATMs that accept this card?

## automatic_top_up

- how do I top up my money automatically
- How low does the balance have to be before the system updates?
- If I will be traveling, is there a way to auto top-up my card on certain days?
- When I travel, can it automatically add money in certain intervals?
- Where do I find the auto top up option?

## balance_not_updated_after_bank_transfer

- Can you tell me how long it would take, to make a transfer from France? I made one 2 days ago and its not there yet.
- Im going to need to make a transfer from a UK account but I need it to go through ASAP. Is that going to be possible or will it take forever?? Im hoping it will be a couple hours and not a couple weeks.
- Where is the transfer to my account?
- After transfering some money my balance hasn't changed.
- I am still waiting on my bank transfer

## balance_not_updated_after_cheque_or_cash_deposit

- What's going on with my balance? Shouldn't it be a bit higher since I deposited a cheque a day ago?
- Why is the cash deposit not showing up in my account?
- How can I get the cash deposit to show up on my account?
- Why did the cash deposit not show up in my account?
- I deposited money in the form of a cheque, but my balance has not increased.

## beneficiary_not_allowed

- I have a cryptocurrency exchange that won't go through. Please help me process it.
- i tried to make a transfer to a beneficiary and it didn't go through
- Why is my beneficiary not working?
- Is there something wrong with the transferring functions? I keep trying to transfer funds and only get an error message.
- Hello - I'm on the app and trying to purchase crypto. It's not going through. What am I doing wrong?

## cancel_transfer

- How can I cancel this transaction?
- Help me cancel my transaction
- I need urgent help. I realize I sent my payment to the wrong account number. I made a typo. Please cancel the transfer now. There isn't an option from the app.
- Yesterday, I made an incorrect payment to the wrong account for my rent payment. I need this addressed as soon as possible and the funds transferred to the correct account by no later than tomorrow.
- I accidentally made a transaction to the wrong account.

## card_about_to_expire

- My card is about to expire. How do I get a new one?
- My card is about to expire. How much does it cost to order a new one and how fast will I get it?
- how long and how much does it cost for new card
- Are there any express fees if i want my new card faster?
- My card's expiring, what happens now?

## card_acceptance

- In what places can I use my card?
- places i can use the card
- Will filling stations accept my card?
- Is there a list of where I can use my card?
- Where can I use my card?

## card_arrival

- My card appears to have never arrived?
- How long should it take for my new card to arrive in them mail? What should I do if I never receive it?
- How much longer is it going to take to get my new card?
- I was expecting my new card and am wondering why I haven't received it yet?
- Does the package with my card have tracking?

## card_delivery_estimate

- How long is delivery to the US?
- are you sending me my card?
- Can you tell me when my card will arrive?
- Can I have it delivered on the date I need it delivered?
- How long will I have to wait for my new card?

## card_linking

- Where do I need to go in the app to enter my card info?
- Is it possible to reactivate the card I thought I lost but found this morning in my jacket?
- I deactivated my card but would like to reactivate it.
- Can I add a card that I just found (again) to the app?
- I found my lost card in my jacket pocket this morning so I'd like to reactivate it please.

## card_not_working

- What should I do if I can't use my card?
- I need clarity on why my card is not working.
- I can't get my actual card to work
- Why can't I use my card?
- Why is my card not working anymore?

## card_payment_fee_charged

- I paid with my card and ended up being charged a fee.
- i have used my card online before and wasn't charged, why am i charged now
- This fee shouldn't be there after I paid with a card.
- What are these fees i am paying?
- What is the charge for paying with my card?

## card_payment_not_recognised

- I swear that there are 2 payments on the app that I didn't make.  Could my card me stolen?  Please advise what I should do.
- I'm checking the app and I see a payment that's not mine.
- I'm worried that my card has been compromised because I see a payment that I didn't make.
- I found an unauthorized card payment
- The app is showing a payment I never made.

## card_payment_wrong_exchange_rate

- Seems like the exchange rate for my payment last Saturday was wrong. I was charged extra.
- I bought an item at the wrong exchange rate.
- The currency exchange for my purchase in foreign currency is incorrect.
- I wasn't charged the correct exchange rate for an item I purchased.
- I bough an item and the exchange rate was incorrect.

## card_swallowed

- I can't get my card out of the ATM
- My card was taken by the ATM.
- The ATM machine would not give my card back
- My card got stuck in an ATM.
- How do I retrieve my card from the machine?

## cash_withdrawal_charge

- How come I got charged extra for withdrawing cash?
- An ATM fee was attached to my recent withdrawal.
- Why was my account assessed a fee for an ATM transaction?
- I am not supposed to be charged a cash withdrawal fee, but I was.
- When I withdrew money from my account the other day, I noticed that there was a fee.  I didn't think that there were any fees for withdrawals...?  How much will I be charged?

## cash_withdrawal_not_recognised

- There is an error, the app says I made an ATM withdrawal and I didn't.
- Why is there extra cash in my account?
- A cash withdrawal is showing up that I didn't do.
- Hello, Please look into this matter urgently. As i have lost my wallet and i can see one withdrawal, now i do not want to loose more money.
- I checked the app and saw an extra cash withdrawal that I didn't authorize

## change_pin

- Where can I update my pin number?
- How do I change my PIN?
- Can I change my PIN on holiday?
- I need to change my PIN. Can I do that at a cash machine?
- How can I alteration my PIN?

## compromised_card

- How do I freeze my card? I think someone is using it to make a bunch of online transactions.
- There are transactions that I don't remember making, i think someone might have gotten my card details and is now using it.
- I'm not certain, but someone may be using my card.
- i didnt make these transactions, i think my card details might be stolen
- think someone is using my card with permission

## contactless_not_working

- Do I need to make a regular payment before a contactless one?
- The contactless I have won't work.
- Why wouldn't the contactless payment work when I tried to pay at the bus today?
- What is the reason when I tried to pay contactless at the bus, it didnt work?
- What can I do if contactless doesn't work?

## country_support

- I live in the UK. Can I get a card?
- Where do I need to live to get support?
- Now that I live in the US how can I get a card?
- I am from the EU, can I sign up?
- What countries have access to this service.

## declined_card_payment

- Can you tell me why my card keeps getting declined every time I try to use it?
- why couldn't I use my card at a store?
- My card was not accepted in a shop
- The payment for the card did not go through
- I had a decline on my card. Why?

## declined_cash_withdrawal

- ATM apparently not working?  Couldn't access funds in my account?
- The ATM will not let me get cash, WHY?
- Is there something wrong with my ATM Card?  Tried using it earlier and it did not work.
- Hi, My card withdrawal was declined this morning. It was working fine till yesterday. Please check and inform me.
- Is my card working? It's the first time I tried using it I tried to get money out of an ATM, but got nothing.

## declined_transfer

- How come my transfer got declined
- My transfer was rejected
- I tired to move my money, but my transfer was declined.
- It appears my transfer was declined.
- I have no idea why but my transfers keep getting declined. I have double checked all the recipient details several times already and they're definitely correct.

## direct_debit_payment_not_recognised

- The app is showing a direct debit transaction that I did not perform
- There is a direct debit set up that I didn't create.
- I just noticed that I supposedly made a payment to a seller a while back. The problem is, I don't recognize the seller. There must be a way to see who it is or track the payment. Can you do that, because I don't remember this transaction?
- I have an unauthorized direct debit on my account
- There is a payment showing on my app that I didn't do. Will you please cancel this payment and refund my money ?

## disposable_card_limits

- How limited is a virtual card?
- Help me create several temp cards every day.
- Can you tell me the restrictions for the disposable cards?
- How many disposable cards can I own?
- Can i make several disposable cardsper day?

## edit_personal_details

- where can I change my address?
- How to change my address.
- I need to update my personal details
- Where can I modify my information?
- I moved.  I need to update my details.

## exchange_charge

- If I need to exchange currency is there an extra fee?
- Is there any type of fee for currency exchange?
- What are the currency exchange fees?
- How much extra will I be charged for exchanging foreign currency?
- How much does it cost to exchange currencies?

## exchange_rate

- How do you calculate exchange rates?
- What are the most current exchange rates?
- What are your international exchange rates?
- How's the exchange rate?
- I would like to know what your exchange rates are.

## exchange_via_app

- I do not need GBP, I need AUD, how do I convert it?
- Does this app exchange currencies?
- I am trying to find out how to exchange currency X with currency Y.
- How can I change USD to GBP?
- Can I get some money exchanged?

## extra_charge_on_statement

- What is this extra pound charge for?
- Why have I been charged an extra pound?
- Can you please check why I am having this extra fee on my statement.
- There is an odd 1£ charge that appears as pending on my statement. What's the reason for that? I haven't purchased anything for a pound.
- How long will the $1 charge show as pending?

## failed_transfer

- I've been trying to do a transfer multiple times and have failed? Is the system down?
- The transfer keeps failing , I tried to transfer some money to friends this morning but it keeps getting rejected for some reason, Would you please check the issue?
- Why won't my transfer go through?
- What are your policies for card transfers?
- Says my transfer can't be completed?

## fiat_currency_support

- I need to know what flat currencies you support for holding and exchange.
- What options do I have for holding currencies?
- Is the EUR accepted for exchanges?
- If I request that my funds be held, what currencies do you use?
- Which fiat currencies are supported for holding and exchanging?

## get_disposable_virtual_card

- Can i get a throw away card
- What is the function of the disposable cards?
- I would like to know more about what a disposable virtual card is?
- How do I request a disposable virtual card?
- Can I get a disposable virtual card?

## get_physical_card

- When do I get my PIN?
- When do I receive my PIN
- How long does it take for me to get my pin
- In regards to the PIN of the card?
- Do you deliver the PIN separately?

## getting_spare_card

- I would like to purchase another card.
- Do you charge for sending out more cards?
- how is it possible to add another card to account
- How do I get another card
- How many physical cards am I allowed to have?

## getting_virtual_card

- I want a virtual card!
- Please explain to me the process of getting a virtual card.
- I have lost my card, but need to place an online order! How do I get a virtual card instantly?
- How can I receive a virtual card?
- where can i have a virtual card

## lost_or_stolen_card

- Is there any way for you to find my card?
- I think my card was stolen.
- My card got stolen!
- Could you please freeze my card immediately?
- My card is stolen.  Help!

## lost_or_stolen_phone

- I lost my phone! Will my card still work?
- I believe I left my smartphone at the hotel I was staying at.
- phone is gone, what should i do
- I can't use the app because I got mugged yesterday and they took everything. I need some help.
- lost my phone, what is account security?

## order_physical_card

- can i get a physical card online
- Do you ship your cards anywhere?
- Send me a physical card
- how much for a physical card?
- Is a non-electronic card available as well

## passcode_forgotten

- I've forgotten my passcode. Can I reset?
- Need a new passcode.
- I forgot the code I need to get into the app.
- I don't know my password anymore.
- I need to reset my passcode. How do I do it?

## pending_card_payment

- I was double charged, and the second charge is showing as "pending". How long will it be before I get my money back once the second charge has been refunded?
- I was wondering how long does it take for a payment to go thru? It seems my last payment is stuck and hasn't moved.
- What does a pending transaction mean?
- I did a payment with my card but seem that didn't work, it's still listed as pending since a while ago. When does this actually go through?
- What's the pending length for credit transactions? I've had one in my pending category now for days and it won't move to processed.

## pending_cash_withdrawal

- Why does it still charge me even though I was unable to withdraw money from the ATM?
- If I have already completed a cash withdrawal at an ATM, is it normal for it to show as a pending transaction on the app?
- My account was charged for a withdraw I tried to make that was decline.
- My transaction is still showing that is pending from my cash withdrawal.
- How long before I can see that my cash withdrawal has taken place?

## pending_top_up

- My top up hasn't gone through yet, why?
- I just made a top-up but it shows as pending! I use your service all the time and have never had a problem before. Why does it keep showing up as pending?
- Where to check top ups pending?
- Why is my top up not completing?
- I'm pretty sure my top up is still pending.

## pending_transfer

- My transfer is still pending and I know the account numbers are correct.  Please help.
- How long do I have to wait for the transfer to be finalized?
- I did a transfer but its still pending
- I transferred money to another country several days ago, but my transaction is still pending. i have checked that the accounts are keyed in correctly. what sees to be the problem?
- Hello, I went ahead and checked my account details to be sure, and they are definitely correct.  I've had a transfer pending for a while, and I can't understand why it hasn't gone through yet.

## pin_blocked

- How do I unblock my PIN?
- How do I take a block off my card?
- How can I reset my darned PIN number?
- How do I unblock my card?
- What should I do if I exceed my PIN tries?

## receiving_money

- My salary is in GBP; how can I note this in the app?
- I was wondering, Can I get my pay in another currency?
- Will my employer be able to pay me with this service
- Do you know if I can use this for my salary?
- Can I get paid in another currency?

## request_refund

- How do I get a refund for something I bought?
- Is it possible to refund an item?
- I need your help to get a refund for an item I just bought, can you cancel the payment since what I bought hasn't arrived yet.
- I need a refund. This is not what i wanted.
- What is the return policy?

## reverted_card_payment?

- Please help me with my card payments which keeps getting reverted whenever i do online shopping. I am having this problem since last two weeks.
- what happens to the funds if a merchant refuses the payment
- Did a card payment that I made get cancelled?
- My card payment has been cancelled
- I wanted to purchase something online but the payment was returned back to me. This has been going on for a couple of weeks. Please tell me what is going on here?

## supported_cards_and_currencies

- What currencies can be used for top up?
- why wont my american express work to add money
- How do I transfer funds from my American Express into my account?
- What US credit cards do you accept?
- Do you accept credit cards from the US

## terminate_account

- Your company is lame. Shut down all my account services right now.
- I want to end my account
- Please delete my account.
- I need to close my account.  Your company is terrible!
- make my account go away

## top_up_by_bank_transfer_charge

- Can you tell me the total cost of a transfer?
- Please tell me about SWIFT transfers at this bank.
- Will there be any charges for money received?
- Am I going to be charged for topping up by transfer?
- Will I be charged a fee for a SEPA transfer?

## top_up_by_card_charge

- What top up charges are there for US cards?
- What will happen if I want to add money using an international card? Will I run into any fees?
- Are there any fees if I use a European bank card for a top up?
- How much does it cost to us US cards?
- When using a US card, what is the cost for a top up/off?

## top_up_by_cash_or_cheque

- Can I submit a check or cash payment?
- Where's the button to top up with a cheque?
- How do you top up with a cheque?
- Are cheques accepted for a top up?
- Is there such thing as top up by cheque?

## top_up_failed

- I tried to top-up but it got denied.
- So, I tried topping up my card for the today. Unfortunately, it failed. A couple of days back I used it and it works fine. Can you double check and tell me what's going on?
- Why has my top up failed?
- I'm not sure if my pop-up went through.
- I need information explaining why my top-up failed to go through

## top_up_limits

- what is the top up limit
- What is the top-ups limit?
- how much can i top up?
- Can I increase my top-up maximum?
- How many top-ups am I allowed to do?

## top_up_reverted

- Can you explain to me why a top up would be reverted?
- Why is my top-up showing as reverted?
- I think my top up was reversed.
- My top-up was revoked.
- What reasons could cause my top up to be reverted

## topping_up_by_card

- Is my account able to be topped up by my friends?
- I'd like to transfer funds using my credit card.
- Top up not available in my wallet.
- I am missing some funds from my account - I tried to transfer them using my credit card number, and it disappeared.
- My friends want to top up my account

## transaction_charged_twice

- I have duplicate charges for the same transaction
- Hello. I checked my transactions and saw I was double charged for a restaurant visit. Can I get my money back?
- My card got charged twice for the same thing!
- I got double charged for a payment so how do I fix that?
- Why is there more then one charge on my card I only paid for one not twice how can I fix this?

## transfer_fee_charged

- A receiver made me aware that they did not receive the full transfer that I made. The amount was showing to be a bit less. I now have to make a second transfer just to make up the difference. Can you reach out and let me know what's going on?
- There is a fee for a transfer, please explain that to me.
- Are transfers not free? I didn't know I would be charged for transfers.
- When I made a transfer I was charged extra.
- Why is there a fee for my transfer?

## transfer_into_account

- How do I go forth with bank transfers for top up accounts?
- How can I move money from my account at a different bank to the account I have at this bank.
- How does tranferring money into my account work?
- How do I top up my card?
- I have an account at another bank, but I want to transfer some of the money to my account here.
.

## transfer_not_received_by_recipient

- I sent money.  They haven't received it.
- My new landlord says he hasn't received the rent payment that I transferred a couple days ago. I've already checked the account numbers and they are correct. Can you tell me what's going on with this transaction that the transfer isn't showing up on my landlord's end?
- Why didn't my friend's transaction arrive yet?
- I have done a transfer within the country the day before yesterday, but it's still not there yet. Can you please check what's going on with that, the account number definitely is the right one, I've checked that several times already.
- I am still awaiting the completion of the transaction.

## transfer_timing

- How long is the transfer?
- I need to transfer funds from China and quick expedition is crucial. Approximately how long does it take for a transfer from China to go through?
- I'm having money transferred from Europe, how long will this take?
- How long will it take to transfer something to China urgently?
- how soon will I see the transfer in my account?

## unable_to_verify_identity

- It can take between 10 minutes to an hour before you hear back from us about the verification result.  Please try again if your verification fails.  Make sure you double check that images are clear and all document photos are readable without blur or glare. You have to be 18 or older and live in the European Economic area or live in Switzerland to be able to open an account.
- I can't verify identity through the app.
- What's wrong with my ID? I can't verify it.
- Why doesn't the app believe I am who I say I am?
- Hearing back from us regarding your important verification results may take 10 minutes to one hour time.  If verification results do fail, double-check to make sure all of your images are clear --  make sure your photos have no glare or blurring. Note: These photos need to be readable as well.  You also need to be 18 years of age or older.  You must be a resident of Switzerland or the European Economic Area to open a new account.

## verify_my_identity

- Can I get a full list of instructions for identity checks?
- Can you tell me what I need for identity validation?
- Do I need any kind of documentation for the identity check?
- What form of identification is accepted?
- What do I need to show who I am?

## verify_source_of_funds

- I want to know the source of my funds.
- I need to know where do my funds come from
- my money, where is it coming from?
- Why do I need to verify my funds?
- What are the sources for the funds in my account?

## verify_top_up

- Can you show me how to verify the top-up card?
- How do I find the code needed in order to verify my top-up card?
- How do I find the verification code for my top-up card?
- I can't see a verification code anywhere
- why do you verify the top up

## virtual_card_not_working

- Why is my disposable card not working?
- My Virtual card was rejected for a car rental. Why?
- My disposable virtual card has been rejected by the merchant earlier today. What should I do?
- My virtual card is just not going through.
- I need help getting the virtual card to work.

## visa_or_mastercard

- Do I get a choice between Visa and Mastercard?
- Will you guys do Visa or Mastercard?
- I like to Mastercard rather than Visa.
- I would like to get a Visa card
- May I choose between Visa and Mastercard?

## why_verify_identity

- Why am I being asked to have an identity check
- My Identity verification hasn't passed yet is it possible to use my account?
- Why am I required to do an identity check?
- Can I already use my account although the identity verification has not passed yet?
- What is the purpose for verifying my identity?

## wrong_amount_of_cash_received

- I tried withdrawing but my cash is not showing up?
- The atm didn't give me all my cash
- How can I request cash back? The ATM just gave me a different amount than what I've been actually charged though...
- Cash withdrawal was incorrect at ATM.
- The ATM didn't give me enough money.

## wrong_exchange_rate_for_cash_withdrawal

- The exchange rate was messed up from the ATM
- I was abroad and needed some cash, but I think the wrong exchange rate was applied to the transaction.
- My exchange rate is wrong when I get cash.
- I need an accurate exchange rate, when I make my withdrawals.
- Why is the exchange rate wrong for my cash withdrawal?
